"""Requests to the shop, each with the tool it needs: generated from templates, seeded."""
import random
import re

ASK = {"find_order": ["Where is order {n}?", "What is the status of order {n}?",
                      "Has order {n} been sent?", "Show me order {n}.",
                      "When was order {n} placed?"],
       "search_orders": ["What has {c} ordered?", "Which orders are for a {p}?",
                         "Show the orders of {c}.", "Who bought a {p}?"],
       "get_customer": ["Which city does {c} live in?", "Where does {c} live?",
                        "Tell me about {c}.", "What is the city of {c}?"],
       "check_stock": ["How many {p}s are left?", "Is the {p} in stock?",
                       "Do we still have a {p}?", "How many units of {p} do we hold?"],
       "cancel_order": ["Cancel order {n}.", "Please stop order {n}.",
                        "{c} wants order {n} called off.",
                        "Drop order {n}, it is not wanted."],
       "change_city": ["{c} has moved to {city}.", "Change the city of {c} to {city}.",
                       "Update the city of {c}: {city}.", "{c} now lives in {city}."]}


def requests(customers, stock, orders, per_tool=40, seed=0, ask=ASK):
    """[(request, tool)]: per_tool requests for each tool of ask, values from the shop."""
    rng, out = random.Random(seed), []
    for tool, forms in ask.items():
        for i in range(per_tool):
            o = rng.choice(list(orders.values()))
            out.append((forms[i % len(forms)].format(n=o.number, c=o.customer, p=o.product,
                        city=rng.choice(("Arden", "Bray", "Colm", "Dunmore"))), tool))
    return out


def fill(schema: dict, request: str, customers) -> dict:
    """A STAND-IN for the arguments a model writes: a number for an integer, a customer's
    name for name, a product for product, the last capitalised word for city, the request
    for query."""
    from shop import PRODUCTS
    words, args = re.findall(r"[\w#]+", request), {}
    for field in schema["properties"]:
        if schema["properties"][field].get("type") == "integer":
            found = [w for w in words if w.isdigit()]
        else:
            found = {"name": [w for w in words if w in customers],
                     "product": [w.rstrip("s") for w in words if w.rstrip("s") in PRODUCTS],
                     "city": [w for w in words if w[0].isupper()][-1:],
                     "query": [request]}[field]
        if found:
            args[field] = int(found[0]) if found[0].isdigit() else found[0]
    return args
