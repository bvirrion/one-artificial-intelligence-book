"""Exercise 6: the careless fixer at SLIP 0.25 against a steadier one at SLIP 0.10, paired
on tasks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import agents  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from suite import load  # noqa: E402

runs = {}
for slip in (0.25, 0.10):
    agents.SLIP = slip
    runs[slip] = run_suite(load(), agents.AGENTS["careless"], trials=5)
    print(f"SLIP {slip:.2f}: success {runs[slip].success().fmt()}")
test = runs[0.25].compare(runs[0.10])
print(f"steadier minus careless, paired on 12 tasks: {test.interval.fmt()}")
