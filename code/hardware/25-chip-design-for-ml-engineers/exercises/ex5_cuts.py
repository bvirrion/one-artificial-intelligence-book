"""Exercise 25.5: the 16-bit array multiplier cut by 0 to 3 pipeline registers placed evenly
between its rows: the depth of each stage, the slowest stage, and the flip-flops added."""
import common  # noqa: F401
from arraymult import multiplier

net, product, starts = multiplier(16)
for registers in range(4):
    cuts = {starts[(k + 1) * len(starts) // (registers + 1)] for k in range(registers)}
    level, depths, held = {}, [], 0
    for k, (_, out, x, y) in enumerate(net.gates):
        if k in cuts:
            depths.append(max(level.values()))
            later = {w for _, _, *ins in net.gates[k:] for w in ins} | set(product)
            held += sum(1 for w in level if w in later)
            level = dict.fromkeys(level, 0)
        level[out] = 1 + max(level.get(x, 0), level.get(y, 0))
    depths.append(max(level[w] for w in product))
    print(f"{registers} registers: stages {depths}, slowest {max(depths)}, flip-flops {held}")
