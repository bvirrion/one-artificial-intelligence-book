from gate import model, slices
from lab import harness as h
from lab.evalstats import holm

rows = []
for name, suite in slices().items():
    old, new = h.run(suite, model("B")), h.run(suite, model("candidate"))
    d = old.compare(new)
    rows.append((name, len(suite.items), old.score()["all"].estimate, d))
decided = holm([d.test.p for *_, d in rows])  # seven slices, seven tests
for (name, n, b, d), ok in zip(rows, decided, strict=True):
    print(f"{name:<18} n {n:>3}  B {b:.3f}  candidate - B {d.interval.estimate:+.3f}  "
          f"p {d.test.p:.2g}  McNemar p {d.mcnemar.p:.2g}  {'REGRESSION' * ok}".rstrip())
