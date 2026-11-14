"""Exercise 2: the selector's two signals, meaning (word vectors) and shared words (BM25), each
alone and mixed, on clear descriptions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from asks import requests  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from selector import Selector  # noqa: E402
from shop import CLEAR, PLAIN, shop, tools  # noqa: E402

customers, stock, orders = shop()
asks = requests(customers, stock, orders)
for name, words in (("plain", PLAIN), ("clear", CLEAR)):
    schemas = ToolRegistry(tools(customers, stock, orders, words)).schemas()
    for lexical in (0.0, 0.5, 1.0, 1000.0):
        selector = Selector(schemas, lexical=lexical)
        right = sum(selector.pick(t) == k for t, k in asks)
        print(f"{name}: shared words weigh {lexical:6}: right tool {right / len(asks):.3f}")
