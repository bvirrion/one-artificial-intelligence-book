"""Weekend problem: the reading list. Per series, the errors of the system (answers that do not
cite the source), Wilson intervals, the series that can be trusted at a stated error rate,
the questions needed to show it, and the same with six series looked at together."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import wilson, z_for  # noqa: E402
from lab.harness import Scripted, run  # noqa: E402
from project import CITATIONS, answer  # noqa: E402

results = run(CITATIONS, Scripted(answer, "BM25 top 5, best sentence"), cache=False)
errors, n = {}, {}
for r in results.records:
    d = r["meta"]["domain"]
    errors[d], n[d] = errors.get(d, 0) + (not r["passed"]), n.get(d, 0) + 1
print("Part I: errors per series, Wilson 95 % interval")
for d in sorted(n):
    low, high = wilson(errors[d], n[d], z_for(0.95))
    print(f"  {d:10} {errors[d]:3} of {n[d]:3}  rate {errors[d] / n[d]:.3f}  [{low:.3f}, {high:.3f}]")
print("Part II: on the list at rate r when the interval's upper end is below r")
for rate in (0.3, 0.4, 0.5, 0.6, 0.7):
    listed = [d for d in sorted(n) if wilson(errors[d], n[d], z_for(0.95))[1] < rate]
    print(f"  r {rate:.1f}: {listed}")
print("Part III: questions with no error needed for an upper end below r")
for rate in (0.10, 0.05, 0.01):
    exact = math.ceil(math.log(0.05) / math.log(1 - rate))
    w = next(m for m in range(1, 100000) if wilson(0, m, z_for(0.95))[1] < rate)
    print(f"  r {rate:.2f}: rule of three {3 / rate:.0f}, exact {exact}, Wilson {w}")
m = n["math"]
print(f"  25 error-free questions: rule of three {3 / m:.3f}, exact {1 - 0.05 ** (1 / m):.3f}, "
      f"Wilson {wilson(0, m, z_for(0.95))[1]:.3f}")
need = next(m for m in range(20, 100000) if wilson(round(0.35 * m), m, z_for(0.95))[1] < 0.4)
print(f"  errors at 0.35, upper end below 0.4: {need} questions, {round(0.35 * need)} errors")
print(f"  six series at the rate, each listed with chance 0.025: "
      f"one or more {1 - 0.975 ** 6:.3f}")
level = 1 - 0.05 / 6
print(f"Part IV: six series at once, each at level {level:.4f} (z {z_for(level):.3f})")
for rate in (0.4, 0.5, 0.6, 0.7):
    listed = [d for d in sorted(n) if wilson(errors[d], n[d], z_for(level))[1] < rate]
    print(f"  r {rate:.1f}: {listed}")
