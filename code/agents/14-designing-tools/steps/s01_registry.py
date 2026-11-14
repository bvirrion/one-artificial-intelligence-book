import json
import textwrap

from lab.agent import count_tokens
from lab.tools import ToolRegistry
from shop import shop, tools

customers, stock, orders = shop()
registry = ToolRegistry(tools(customers, stock, orders))
print(f"{len(customers)} customers, {len(stock)} products, {len(orders)} orders (generated)")
print(orders[1042].line())
shown = registry.schemas()
print(textwrap.fill(json.dumps(shown[0]), 90))  # what the model reads of one tool
print(textwrap.fill("tokens a tool: " + ", ".join(f"{s['name']} {count_tokens(json.dumps(s))}"
                                                  for s in shown), 90))
print(f"all six schemas: {count_tokens(json.dumps(shown))} tokens, in every request")
print(registry.call("find_order", {"number": 1042}).text())
print(registry.call("find_order", {"number": "1042"}).text())
print(registry.call("check_stock", {"product": "lamps"}).text())
