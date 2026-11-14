"""Exercise 4: the rule agent's slip rate from 0 to 0.3: pass@1, pass^5, and pass^5 predicted
as if every trial of every task passed with the same chance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import agents  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402

print("slip   pass@1  pass^5  pass@1^5")
for slip in (0.0, 0.05, 0.15, 0.3):
    agents.SLIP = slip
    res = run_suite(agents.desk(), agents.rule(), trials=5)
    print(f"{slip:<5}  {res.pass_at(1):.3f}   {res.pass_hat(5):.3f}   {res.pass_at(1) ** 5:.3f}")
