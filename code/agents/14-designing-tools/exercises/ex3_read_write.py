"""Exercise 3: requests to read that the selector sends to a tool that writes, and what the
write would do with the arguments the stand-in fills."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from asks import fill, requests  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from selector import Selector  # noqa: E402
from shop import CLEAR, shop, tools  # noqa: E402

customers, stock, orders = shop()
registry = ToolRegistry(tools(customers, stock, orders, CLEAR))
selector = Selector(registry.schemas())
reads = [(t, k) for t, k in requests(customers, stock, orders)
         if registry.get(k).effects == "read"]
harmful = 0
for text, _ in reads:
    pick = registry.get(selector.pick(text))
    if pick.effects == "write":
        harmful += 1
        if harmful == 1:
            print(f"{text} -> {pick.name} {fill(pick.schema, text, customers)}")
print(f"{len(reads)} requests to read; {harmful} would go to a tool that writes")
