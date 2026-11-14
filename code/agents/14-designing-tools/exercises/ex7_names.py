"""Exercise 7: what the selector gets from a tool's name, and from its description."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from asks import requests  # noqa: E402
from selector import Selector  # noqa: E402
from shop import CLEAR, PLAIN, shop  # noqa: E402

customers, stock, orders = shop()
asks = requests(customers, stock, orders)
blank = "tool_" + "abcdef"
for label, schemas in (
        ("names only", [{"name": n, "description": ""} for n in PLAIN]),
        ("plain description, no name", [{"name": f"tool_{c}", "description": PLAIN[n]}
                                        for c, n in zip(blank[5:], PLAIN, strict=True)]),
        ("clear description, no name", [{"name": f"tool_{c}", "description": CLEAR[n]}
                                        for c, n in zip(blank[5:], CLEAR, strict=True)]),
        ("name and clear description", [{"name": n, "description": CLEAR[n]} for n in CLEAR])):
    selector = Selector(schemas)
    names = dict(zip(selector.names, PLAIN, strict=True))
    right = sum(names[selector.pick(t)] == k for t, k in asks)
    print(f"{label:27}: right tool {right / len(asks):.3f}")
