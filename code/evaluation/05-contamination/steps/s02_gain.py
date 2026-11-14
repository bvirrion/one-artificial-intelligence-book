from bench import benchmark, reworded
from lab.evalstats import paired_diff
from lab.harness import run
from leak import tuned

bench = benchmark(seed=5)
parts = {"leaked 40": bench.items[:40], "other 360": bench.items[40:],
         "leaked, reworded": tuple(reworded(it) for it in bench.items[:40]),
         "all 400": bench.items}
clean, leak = tuned("clean"), tuned("leak")
for name, items in parts.items():
    suite = bench.replace(items=items, name=name)
    a, b = (list(run(suite, m).per_item("passed").values()) for m in (leak, clean))
    test = paired_diff(a, b)  # the same items, so the differences
    print(f"{name:<17} clean {sum(b) / len(b):.3f}  leak {sum(a) / len(a):.3f}  "
          f"gain {test.interval}  p {test.p:.3f}")
