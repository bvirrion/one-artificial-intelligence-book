"""Exercise 8: one tool an action against one tool for the workflow: cancel each customer's
latest open order with search_orders and cancel_order, or with cancel_latest_order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import count_tokens  # noqa: E402
from lab.tools import Tool, ToolRegistry  # noqa: E402
from shop import shop, tools  # noqa: E402

customers, stock, orders = shop()


def cancel_latest(a):  # the workflow as one tool: find, choose, cancel
    mine = [o for o in orders.values() if o.customer == a["name"] and o.status != "cancelled"]
    latest = max(mine, key=lambda o: o.day)
    orders[latest.number] = latest._replace(status="cancelled")
    return f"order {latest.number} cancelled ({latest.day}, the latest of {len(mine)})"


registry = ToolRegistry(tools(customers, stock, orders) + [Tool(
    "cancel_latest_order", "Cancel a customer's latest open order, by the customer's name.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    cancel_latest, "write")])
calls, wrong, tokens = {"actions": 0, "workflow": 0}, {"actions": 0, "workflow": 0}, 0
for name in customers:
    truth = max((o for o in orders.values() if o.customer == name and o.status != "cancelled"),
                key=lambda o: o.day)
    found = registry.call("search_orders", {"query": name}).text().splitlines()
    pick = max((line for line in found if "cancelled" not in line), key=lambda x: x[-10:])
    wrong["actions"] += int(pick.split()[1].rstrip(":")) != truth.number  # then cancel_order
    calls["actions"], tokens = calls["actions"] + 2, tokens + count_tokens("\n".join(found))
    done = registry.call("cancel_latest_order", {"name": name}).text()
    wrong["workflow"] += int(done.split()[1]) != truth.number
    calls["workflow"] += 1
print(f"latest open order of each of {len(customers)} customers cancelled:")
for way in calls:
    print(f"  {way:8}: {calls[way]} calls, {wrong[way]} the wrong order")
print(f"  the actions' search results: {tokens:,} tokens\n  last workflow call: {done}")
