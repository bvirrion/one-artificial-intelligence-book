"""The sampler's whole stacks, not only their last function: each stack through the step folded
into one line (callers joined by ';', then the count), and each function's inclusive count, the
samples in which it is anywhere on the stack."""
import collections
import sys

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
inclusive = collections.Counter()
for line, n in folded.items():
    for name in set(line.split(";")):
        inclusive[name] += n
total = inclusive["step"]
for name in ("step", "product", "bookkeeping", "<genexpr>", "helper"):
    print(f"{name:12s} inclusive {inclusive[name] / total:6.1%}")
