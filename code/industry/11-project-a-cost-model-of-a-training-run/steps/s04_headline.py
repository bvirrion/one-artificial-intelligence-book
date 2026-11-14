"""The headline, taken as the cost of a model: how many such models a budget would buy, if the
final run were all a model cost."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

ds = cm.runs()["DeepSeek-V3"]
cost = cm.final_run_cost(ds, 2.0)
print(f"cost of a model like DeepSeek-V3: ${cost / 1e6:.3f}M")
for budget in (10e6, 100e6):
    print(f"a ${budget / 1e6:.0f}M budget builds {budget / cost:.1f} of them")
