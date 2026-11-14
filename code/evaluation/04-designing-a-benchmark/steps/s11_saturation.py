from bench import benchmark
from lab.evalstats import paired_diff
from population import matrix, versions

chain = versions()  # BASE fine-tuned for 200 to 3,200 updates
easy = benchmark(seed=4, hard=0.0, name="easy")  # every knob off
main = benchmark(seed=1)
E, M = matrix(easy, chain), matrix(main, chain)
for m, e, s in zip(chain, E.mean(axis=1), M.mean(axis=1), strict=True):
    print(f"{m.name:<6} easy draw {e:.3f}  main benchmark {s:.3f}")
for name, X in (("easy draw", E), ("main benchmark", M)):
    t = paired_diff(X[-1], X[-2])  # the last version against the one before it
    moved = int((X[-1] != X[-2]).sum())
    print(f"{name:<14} B3200 - B2400 = {t.interval}  p {t.p:.3f}  items that differ {moved}")
