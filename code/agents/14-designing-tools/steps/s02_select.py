from collections import Counter

from asks import requests
from lab.tools import ToolRegistry
from selector import Selector
from shop import shop, tools

customers, stock, orders = shop()
registry = ToolRegistry(tools(customers, stock, orders))
selector = Selector(registry.schemas())
asks = requests(customers, stock, orders)  # 40 requests for each tool, from templates
print(asks[0][0], "->", selector.pick(asks[0][0]))
picks = Counter((tool, selector.pick(text)) for text, tool in asks)
right = sum(n for (tool, pick), n in picks.items() if tool == pick)
print(f"right tool: {right} of {len(asks)} ({right / len(asks):.3f})")
for tool in registry.names():
    wrong = {p: n for (t, p), n in picks.items() if t == tool and p != tool}
    print(f"  {tool:14} right {picks[tool, tool]:2} of 40  wrong {wrong or ''}")
