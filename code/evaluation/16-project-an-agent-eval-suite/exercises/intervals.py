"""Exercise 3: the careless fixer's success, clustered by task and as if its 60 trials were
independent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import mean_ci  # noqa: E402
from runs import results  # noqa: E402

res = results("careless")
x = [float(r["passed"]) for r in res.records]
print(f"clustered by task: {res.success().fmt()}  width {res.success().width:.3f}")
wilson = mean_ci(x, method="wilson")
print(f"60 independent trials (Wilson): {wilson.fmt()}  width {wilson.width:.3f}")
print("per task:", [round(v, 1) for v in res.per_task().values()])
