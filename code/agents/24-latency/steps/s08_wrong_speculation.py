import random

from lab.tools import Tool, ToolRegistry

cancelled = []  # the order service's log of cancellations: the world


def lookup(args):
    return f"order {args['order']}: two items, not yet shipped"


def cancel(args):
    cancelled.append(args["order"])
    return f"order {args['order']} cancelled"


schema = {"type": "object", "properties": {"order": {"type": "integer"}},
          "required": ["order"]}
desk = ToolRegistry([Tool("lookup", "Look an order up.", schema, lookup),
                     Tool("cancel", "Cancel an order.", schema, cancel, effects="external")])


def speculate(names, order, reads_only):
    """Start the calls the plan is likely to ask for, before it is read."""
    for name in names:
        if reads_only and desk.get(name).effects != "read":
            continue  # a call that changes the world waits for the plan
        desk.call(name, {"order": order})


for reads_only in (False, True):
    cancelled.clear()
    rng, asked = random.Random(8), 0
    for order in range(1000):  # every message says "cancel my order"
        speculate(("lookup", "cancel"), order, reads_only)
        if rng.random() < 0.6:  # the plan cancels; else it asks which items, first (ASSUMED)
            asked += 1
            if order not in cancelled:  # the speculative result, if any, is used
                desk.call("cancel", {"order": order})
    print(f"reads only {reads_only!s:5}: the plan asked to cancel {asked} orders;"
          f" {len(cancelled)} were cancelled")
