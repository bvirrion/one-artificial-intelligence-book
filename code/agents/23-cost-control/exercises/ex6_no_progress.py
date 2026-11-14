"""Exercise 6: the looping agent of s08 stopped by the loop's own rule, three identical calls in
a row, against a spend limit of 5 cents and the step cap of 200."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from models import PRICES  # noqa: E402
from support import agent, dollars, registry  # noqa: E402

cap = int(0.05 / PRICES["base"]["input"] * 1e6)
for name, kw in (("step cap 200", {}), ("5 cents", {"max_tokens": cap}),
                 ("3 calls alike", {"no_progress": 3})):
    tr = run_agent(agent(4417), registry(down=True), "Where is order 4417?", max_steps=200, **kw)
    print(f"{name:14}: {len(tr.steps):3} steps, ${dollars(tr):.6f}, stop {tr.stop}")
