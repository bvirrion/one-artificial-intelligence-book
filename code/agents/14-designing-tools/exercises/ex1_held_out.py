"""Exercise 1: requests in words the descriptions were not written from: does the lift from
plain to clear descriptions hold?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from asks import requests  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from selector import Selector  # noqa: E402
from shop import CLEAR, PLAIN, shop, tools  # noqa: E402

NEW = {"find_order": ["Is order {n} on its way?", "Tell me the state of order {n}.",
                      "Did order {n} arrive?"],
       "search_orders": ["Find everything {c} has bought.", "Any orders from {c}?",
                         "Who else ordered a {p}?"],
       "get_customer": ["In which town is {c}?", "Give me the details of {c}.",
                        "Look up {c}."],
       "check_stock": ["Can we sell a {p} today?", "What is our {p} count?",
                       "Are {p}s available?"],
       "cancel_order": ["Order {n} must not go out.", "Undo order {n}.",
                        "Kill order {n}, the buyer changed their mind."],
       "change_city": ["{c} lives in {city} from now on.", "New city for {c}: {city}.",
                       "Please move {c} to {city}."]}
customers, stock, orders = shop()
for name, words in (("plain", PLAIN), ("clear", CLEAR)):
    selector = Selector(ToolRegistry(tools(customers, stock, orders, words)).schemas())
    for label, ask in (("written from", None), ("new words", NEW)):
        extra = {"ask": ask} if ask else {}
        asks = requests(customers, stock, orders, per_tool=30, seed=1, **extra)
        right = sum(selector.pick(t) == k for t, k in asks)
        print(f"{name} descriptions, {label:12}: right tool {right / len(asks):.3f}")
