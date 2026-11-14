"""Exercise 7: the desk model at four temperatures, five trials per task: pass@1, pass@5 and
pass^5. Runs are cached like the chapter's (about a minute for each new temperature)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import agents  # noqa: E402

print("temperature  pass@1  pass@5  pass^5  pass@5 - pass^5")
for t in (0.0, 0.3, 0.7, 1.0):
    name = f"model t={t}"
    agents.AGENTS[name] = lambda t=t: agents.model(t)
    res = agents.run(name)
    print(f"{t:>11}  {res.pass_at(1):.3f}   {res.pass_at(5):.3f}   {res.pass_hat(5):.3f}"
          f"   {res.pass_at(5) - res.pass_hat(5):.3f}")
