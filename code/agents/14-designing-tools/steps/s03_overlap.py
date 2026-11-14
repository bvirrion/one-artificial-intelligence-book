from collections import Counter

from asks import fill, requests
from lab.tools import ToolRegistry
from selector import Selector
from shop import CLEAR, shop, tools

customers, stock, orders = shop()
same = "Look up orders: where an order is, what a customer has ordered."
words = {**CLEAR, "find_order": same, "search_orders": same}  # one description, twice
registry = ToolRegistry(tools(customers, stock, orders, words))
selector = Selector(registry.schemas())
swaps, shown = Counter(), False
for text, tool in requests(customers, stock, orders):
    other = {"find_order": "search_orders", "search_orders": "find_order"}.get(tool)
    if other is None or selector.pick(text) != other:
        continue
    result = registry.call(other, fill(registry.get(other).schema, text, customers))
    swaps[tool, "runs" if result.ok else "fails"] += 1
    if result.ok and not shown:
        shown = True
        print(f"{text} -> {other}\n  {result.text().splitlines()[0]}  (ok={result.ok})")
        asked = int("".join(c for c in text if c.isdigit()))
        print(f"  the order asked about: {orders[asked].line()}")
for (tool, outcome), n in sorted(swaps.items()):
    print(f"asked for {tool}: {n} of 40 go to the other tool, which {outcome}")
