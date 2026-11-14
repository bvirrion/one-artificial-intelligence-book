import json
from collections import Counter

from asks import requests
from lab.agent import count_tokens
from lab.tools import ToolRegistry
from selector import Selector
from shop import CLEAR, PLAIN, shop, tools

customers, stock, orders = shop()
asks = requests(customers, stock, orders)
for name, words in (("plain", PLAIN), ("clear", CLEAR)):
    registry = ToolRegistry(tools(customers, stock, orders, words))
    selector = Selector(registry.schemas())
    picks = Counter((tool, selector.pick(text)) for text, tool in asks)
    right = sum(n for (tool, pick), n in picks.items() if tool == pick)
    pair = picks["find_order", "search_orders"] + picks["search_orders", "find_order"]
    print(f"{name}: right tool {right / len(asks):.3f}, find/search swapped {pair} of 80, "
          f"schemas {count_tokens(json.dumps(registry.schemas()))} tokens")
print("still wrong with clear descriptions:")
for (tool, pick), n in sorted(picks.items()):
    if tool != pick:
        text = next(t for t, k in asks if k == tool and selector.pick(t) == pick)
        print(f"  {n:2} x {tool} -> {pick:13} e.g. {text}")
