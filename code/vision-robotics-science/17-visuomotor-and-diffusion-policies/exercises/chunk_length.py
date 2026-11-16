"""Exercise 6: how many of the 8 predicted actions to execute before looking again."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from policies import trained  # noqa: E402
from rollout import evaluate, switches  # noqa: E402

policy = trained("diffusion", horizon=8, steps=6000)
for execute in (1, 2, 4, 8):
    run = evaluate(policy, range(1000, 1050), execute=execute)
    print(f"execute {execute}: success {run.success.mean():.0%}, hit {run.hit.mean():.0%}, "
          f"switches {switches(run.actions).mean():.2f}")
