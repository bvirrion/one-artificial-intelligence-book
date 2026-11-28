"""s06's folded stacks turned into a flame graph's boxes: depth, left edge and width in samples.
Every box is as wide as its function's inclusive count, and sits on its caller."""
import sys

from flame import rectangles
from s01_program import step
from sampler import Sampler

sys.setswitchinterval(1e-4)
with Sampler(period=0.001) as sampler:
    for _ in range(50):
        step()
SEEN = ("step;bookkeeping;<genexpr>", "step;bookkeeping;<genexpr>;helper", "step;product")
folded, other = dict.fromkeys(SEEN, 0), 0
for stack, n in sampler.stacks.items():
    if "step" in stack:
        line = ";".join(stack[stack.index("step"):])
        if line in folded:
            folded[line] += n
        else:
            other += n  # rare stacks, such as the step between its two calls
for line in SEEN:
    print(f"{line} {folded[line]}")
print(f"other stacks through the step: {other}")
for depth, start, width, name in rectangles(folded):
    print(f"depth {depth}  {name:12s} from {start:4d} width {width:4d}")
