from agents import run
from lab.evalstats import mean_ci

print("agent           as if 450 independent   clustered by task      width ratio  worth")
for name in ("rule", "careful", "model", "model, greedy"):
    res = run(name)
    ok = [r["passed"] for r in res.records]
    naive = mean_ci(ok, method="wilson")
    honest = res.success()  # one cluster per task: five trials of one task are not five tasks
    ratio = (honest.high - honest.low) / (naive.high - naive.low)
    print(f"{name:<14}  {naive.estimate:.3f} [{naive.low:.3f}, {naive.high:.3f}]"
          f"   {honest.estimate:.3f} [{honest.low:.3f}, {honest.high:.3f}]"
          f"   {ratio:>10.2f}  {len(ok) / ratio**2:>5.0f}")
