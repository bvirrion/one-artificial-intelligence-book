from collections import Counter

from lab.tools import Tool, ToolError, ToolRegistry
from shop import PRODUCTS, shop, tools
from writer import CITIES, calls

LOOSE = {"number": {}, "product": {}, "name": {}, "city": {}}  # any value at all
TIGHT = {"number": {"type": "integer", "minimum": 1000, "maximum": 1199},
         "product": {"enum": list(PRODUCTS)}, "name": {"type": "string",
                                                     "pattern": "^[A-Z][a-z]+$"},
         "city": {"enum": list(CITIES)}}


def registry(fields, customers, stock, orders):
    def checked(fn):  # the tool itself: numbers as int, and a name it does not know refused
        def run(a):
            if "name" in a and a["name"] not in customers and fields is TIGHT:
                raise ToolError(f"no customer named {a['name']!r}")
            return fn({k: int(v) if k == "number" else v for k, v in a.items()})
        return run
    shop_tools = tools(customers, stock, orders)
    return ToolRegistry([Tool(t.name, t.description, {**t.schema, "properties": {
        k: fields.get(k, v) for k, v in t.schema["properties"].items()}}, checked(t.fn),
        t.effects)
        for t in shop_tools])


for name, fields in (("loose", LOOSE), ("tight", TIGHT)):
    customers, stock, orders = shop()
    reg, seen = registry(fields, customers, stock, orders), Counter()
    for tool, args, wrong in calls(customers, stock, orders):
        result = reg.call(tool, args)
        kind = ("rejected" if not result.ok and "raised" not in result.error else
                "tool raised" if not result.ok else "ran on a mistake" if wrong else "right")
        seen[kind] += 1
    print(f"{name}: {dict(sorted(seen.items()))}")
    print(f"  customers now {len(customers)}, cities {sorted(set(customers.values()))}")
