"""Three of the shop's tools, as plain Python that fails on a bad argument, and three ways of
telling the caller: the traceback as it is, two words, or a message a model can act on."""
import difflib
import traceback
from pathlib import Path

from lab.tools import Tool, ToolError, ToolRegistry
from shop import PRODUCTS
from writer import CITIES

HERE = str(Path(__file__).parent) + "/"


def clear(a, customers):
    """What is wrong with a, said so that it can be fixed: the field, the value, the form."""
    if "number" in a and not str(a["number"]).isdigit():
        return f"number must be the order's digits only, such as 1042; got {a['number']!r}"
    for field, plural, known in (("product", "products", PRODUCTS),
                                 ("name", "names", sorted(customers)),
                                 ("city", "cities", CITIES)):
        if field in a and a[field] not in known:
            lower = {k.lower(): k for k in known}
            near = lower[difflib.get_close_matches(a[field].lower(), lower, 1, cutoff=0)[0]]
            return (f"no {field} {a[field]!r}; did you mean {near!r}? "
                    f"{plural}: {', '.join(known[:6])}")


def registry(kind, customers, stock, orders):
    def cancel(a):
        number = int(a["number"])
        orders[number] = orders[number]._replace(status="cancelled")
        return f"order {number} cancelled"

    def move(a):
        CITIES.index(a["city"]), customers[a["name"]]  # both must exist
        customers[a["name"]] = a["city"]
        return f"{a['name']} now in {a['city']}"

    def told(fn):
        def run(a):
            try:
                return fn(a)
            except Exception:  # noqa: BLE001  how the failure reaches the model is the point
                if kind == "traceback":
                    raise ToolError(traceback.format_exc().replace(HERE, "")) from None
                said = "invalid input" if kind == "vague" else clear(a, customers)
                raise ToolError(said) from None
        return run
    return ToolRegistry([Tool("cancel_order", "Cancel an order.", {}, told(cancel), "write"),
                         Tool("check_stock", "Units left.", {},
                              told(lambda a: f"{stock[a['product']]} {a['product']}")),
                         Tool("change_city", "Set a city.", {}, told(move), "write")])
