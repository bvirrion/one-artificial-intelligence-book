"""Chapter 14's shop: generated customers, products and orders, and six tools over them."""
import random
from typing import NamedTuple

from lab.tools import Tool, ToolError

PRODUCTS = ("lamp kettle chair table clock radio camera bicycle drum hammer ladder rope "
            "jacket bowl plate spoon pillow blanket mirror candle basket bucket telescope "
            "compass").split()
STATUS = ("pending", "paid", "sent", "delivered", "cancelled")


class Order(NamedTuple):
    number: int
    customer: str
    product: str
    quantity: int
    status: str
    day: str

    def line(self) -> str:
        return (f"order {self.number}: {self.quantity} {self.product}, {self.customer}, "
                f"{self.status}, {self.day}")


def shop(seed: int = 0, n: int = 200):
    """(customers {name: city}, stock {product: units}, orders {number: Order}): generated."""
    rng = random.Random(seed)
    first = ("Al", "Be", "Co", "Da", "El", "Fe", "Go", "Ha", "Is", "Ju")
    names = sorted({rng.choice(first) + rng.choice(("ra", "no", "li", "ven", "mar", "sel"))
                    for _ in range(40)})
    customers = {c: rng.choice(("Arden", "Bray", "Colm", "Dunmore")) for c in names}
    stock = {p: rng.randrange(0, 40) for p in PRODUCTS}
    orders = {}
    for number in range(1000, 1000 + n):
        orders[number] = Order(number, rng.choice(names), rng.choice(PRODUCTS),
                               rng.randrange(1, 5), rng.choice(STATUS),
                               f"2026-{rng.randrange(1, 11):02}-{rng.randrange(1, 29):02}")
    return customers, stock, orders


PLAIN = {"find_order": "Find an order.", "search_orders": "Find orders.",
         "get_customer": "Get a customer.", "check_stock": "Check the stock.",
         "cancel_order": "Cancel an order.", "change_city": "Change a customer's city."}
CLEAR = {"find_order": "Where an order is: its status, pending, paid, sent or delivered, and "
                       "when it was placed. Takes the order number.",
         "search_orders": "What a customer has ordered, or who bought a product: the orders "
                          "of a customer or of a product, by name.",
         "get_customer": "Where a customer lives: the city of a customer, by name.",
         "check_stock": "How many units of a product are left in stock, by product.",
         "cancel_order": "Cancel an order: stop it or call it off, by its number.",
         "change_city": "Change the city of a customer who has moved, to the new city."}


def tools(customers, stock, orders, words=PLAIN) -> list[Tool]:
    """The six tools, described in words: a dict of tool name to description."""
    def find_order(a):
        if a["number"] not in orders:
            raise ToolError(f"no order {a['number']}")
        return orders[a["number"]].line()

    def search_orders(a):  # orders that name a word of the query; else the latest five
        q = set(a["query"].lower().split())
        hits = [o for o in orders.values() if q & {o.customer.lower(), o.product}]
        latest = sorted(orders.values(), key=lambda o: o.day, reverse=True)[:5]
        return "\n".join(o.line() for o in (hits[:5] or latest))

    def cancel_order(a):
        orders[a["number"]] = orders[a["number"]]._replace(status="cancelled")
        return f"order {a['number']} cancelled"

    def change_city(a):
        customers[a["name"]] = a["city"]
        return f"{a['name']} now in {a['city']}"

    def obj(**props):
        return {"type": "object", "properties": props, "required": list(props)}
    num, text = {"type": "integer"}, {"type": "string"}
    fns = {"find_order": (find_order, obj(number=num)),
           "search_orders": (search_orders, obj(query=text)),
           "get_customer": (lambda a: f"{a['name']}: {customers[a['name']]}", obj(name=text)),
           "check_stock": (lambda a: f"{stock[a['product']]} {a['product']}",
                           obj(product=text)),
           "cancel_order": (cancel_order, obj(number=num)),
           "change_city": (change_city, obj(name=text, city=text))}
    return [Tool(n, words[n], schema, fn, "write" if n.startswith(("cancel", "change"))
                 else "read") for n, (fn, schema) in fns.items()]
