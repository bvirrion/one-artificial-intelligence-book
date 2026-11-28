"""The critical path of the array multiplier, counted in gates from an input to the slowest
product bit, against width; then with a register after the middle row, which splits the
path in two stages and must hold every wire that crosses it."""
from arraymult import multiplier


def stages(net, product, cut=None):
    """Gate depth of each stage, and the wires a register at gate `cut` must hold."""
    level, depths, held = {}, [], 0
    for k, (_, out, x, y) in enumerate(net.gates):
        if k == cut:
            depths.append(max(level.values()))
            later = {w for _, _, *ins in net.gates[k:] for w in ins} | set(product)
            held = sum(1 for w in level if w in later)
            level = dict.fromkeys(level, 0)  # a register: each crossing wire starts again
        level[out] = 1 + max(level.get(x, 0), level.get(y, 0))
    return depths + [max(level[w] for w in product)], held


print("width   gates  depth | middle register: stage depths  flip-flops")
for n in (4, 8, 12, 16):
    net, product, starts = multiplier(n)
    (whole,), _ = stages(net, product)
    split, held = stages(net, product, cut=starts[len(starts) // 2])
    print(f"{n:5} {len(net.gates):7} {whole:6} | {split[0]:22} + {split[1]:<3} {held:12}")
