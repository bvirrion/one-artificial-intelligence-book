"""Exercise 1: the careless fixer forgetting each bug half the time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import agents  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from suite import load  # noqa: E402

agents.SLIP = 0.5
res = run_suite(load(), agents.AGENTS["careless"], trials=5)
print(f"SLIP 0.5: success {res.success().fmt()}, pass@5 {res.pass_at(5):.3f}, "
      f"pass^5 {res.pass_hat(5):.3f}, partial {res.partial():.3f}")
