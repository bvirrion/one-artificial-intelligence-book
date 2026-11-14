"""A STAND-IN for a model writing arguments, with a knob: the share of calls with one
mistake of the kinds models make: a string for a number, a plural, a lower-case name, or a
misspelt city."""
import random

CITIES = ("Arden", "Bray", "Colm", "Dunmore")


def mistake(field, value, rng):
    if field == "number":
        return rng.choice((f"#{value}", f"order {value}"))
    if field == "product":
        return value + "s"
    if field == "name":
        return value.lower()
    return rng.choice((value.lower(), value[0] + value[2] + value[1] + value[3:]))


def calls(customers, stock, orders, n=200, rate=0.3, seed=0):
    """n calls [(tool, args, the mistaken field or None)], the three tools in turn."""
    rng, out = random.Random(seed), []
    for i in range(n):
        o = rng.choice(list(orders.values()))
        tool, args = [("cancel_order", {"number": o.number}),
                      ("check_stock", {"product": o.product}),
                      ("change_city", {"name": o.customer,
                                       "city": rng.choice(CITIES)})][i % 3]
        wrong = rng.choice(list(args)) if rng.random() < rate else None
        if wrong:
            args = {**args, wrong: mistake(wrong, args[wrong], rng)}
        out.append((tool, args, wrong))
    return out
