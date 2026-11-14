from lab.evalstats import paired_diff
from search import expected_max, final, pool, run

method, base = pool(method=True), pool(method=False)
print("space     lr 10^U(-3.5, -1.5), hidden {16..128}, decay 10^U(-5, -1), batch {16..128},")
print("          warm-up {0, 30, 100, 300} steps; the method adds smoothing U(0, 0.3)")
print("budget    60 settings each for the claim, 27 epochs, one seed (0) per setting")
print("curve     expected best validation accuracy, settings: 1, 8, 60, 200")
for name, xs in (("method", method), ("baseline", base)):
    v = [final(c) for c in xs]
    print(f"  {name:<9}" + "  ".join(f"{100 * expected_max(v, n):.2f}"
                                     for n in (1, 8, 60, 200)))
picked = {"method": max(method[:60], key=final), "baseline": max(base[:60], key=final)}
for name, c in picked.items():
    print(f"chosen    {name}: lr {c['lr']}, hidden {c['hidden']}, decay {c['decay']}, "
          f"batch {c['batch']},")
    print(f"          warm-up {c['warmup']}, smoothing {c['smooth']}")
seeds = range(1, 11)  # fixed before the test images are read, and read once
test = {name: [run(c, s)["test"] for s in seeds] for name, c in picked.items()}
iv = paired_diff(test["method"], test["baseline"]).interval
print(f"test      seeds 1-10: method {100 * sum(test['method']) / 10:.2f}, baseline "
      f"{100 * sum(test['baseline']) / 10:.2f}, difference {100 * iv.estimate:+.2f} "
      f"[{100 * iv.low:+.2f}, {100 * iv.high:+.2f}]")
