import numpy as np
from bench import benchmark, twin
from lab.evalstats import paired_diff
from lab.harness import run
from leak import tuned

bench = benchmark(seed=5)


def passed(items, model, name):
    suite = bench.replace(items=tuple(items), name=name)
    return np.array(list(run(suite, model).per_item("passed").values()))


for variant in ("clean", "leak"):
    model = tuned(variant)
    for name, items in (("leaked 40", bench.items[:40]), ("next 40", bench.items[40:80])):
        own = passed(items, model, name)
        twins = np.mean([passed([twin(it, s) for it in items], model, f"{name} twins {s}")
                         for s in range(5)], axis=0)  # five twins per item
        gap = paired_diff(own, twins)
        print(f"{variant:<6} {name:<9} items {own.mean():.3f}  twins {twins.mean():.3f}  "
              f"gap {gap.interval}")
