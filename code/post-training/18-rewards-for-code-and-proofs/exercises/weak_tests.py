"""Exercise 4: how weak is each single test? For every input x, the wrong programs of at most four
instructions that still return 2x at x."""
from lab import tinycode as tc

outs = {p: [tc.run(p, x) for x in tc.INPUTS] for n in range(1, 5) for p in tc.programs(n)}
right = {p: [o == 2 * x for o, x in zip(v, tc.INPUTS, strict=True)] for p, v in outs.items()}
wrong = [p for p, r in right.items() if not all(r)]
print(f"{len(outs):,} programs of at most 4 instructions, {len(outs) - len(wrong)} correct for dbl")
print("test x   wrong programs that pass it   for example")
for i, x in enumerate(tc.INPUTS):
    fool = [p for p in wrong if right[p][i]]
    print(f"{x:6}   {len(fool):27,}   {' '.join(fool[:4])}")
