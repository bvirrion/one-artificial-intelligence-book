import re

from lab.agent import count_tokens, message_tokens
from shop import shop

customers, stock, orders = shop(n=2000)
oldest = sorted(orders.values(), key=lambda o: o.day)


def list_all(a):  # every order with the status, one a line
    return "\n".join(o.line() for o in oldest if o.status == a["status"])


def list_page(a, limit=20):  # a count, one page, and where the next page starts
    hits = [o for o in oldest if o.status == a["status"]]
    start = a.get("after", 0)
    head = (f"{len(hits)} orders are {a['status']}; showing {start + 1} to "
            f"{min(start + limit, len(hits))}, oldest first; "
            f"next: after={start + limit}")
    return "\n".join([head] + [o.line() for o in hits[start:start + limit]])


def in_view(messages, window=4096):  # oldest go first; a long one keeps its end
    while message_tokens(messages) > window and len(messages) > 1:
        messages = messages[1:]
    text = messages[0]["content"]
    while message_tokens(messages) > window:
        text = text[len(text) // 10:]
        messages = [{**messages[0], "content": text}] + messages[1:]
    return messages


def reader(messages):  # STAND-IN: answers the count from a header, or by counting lines
    if not any(m["role"] == "user" for m in messages):
        return "(no question in view)"
    seen = messages[-1]["content"]
    head = re.match(r"(\d+) orders are", seen)
    return head.group(1) if head else str(seen.count("\norder ") + 1)


task = {"role": "user", "content": "How many orders are pending?"}
print("pending orders:", sum(o.status == "pending" for o in oldest))
for tool in (list_all, list_page):
    out = tool({"status": "pending"})
    seen = in_view([task, {"role": "tool_call", "content": "list_orders pending"},
                    {"role": "tool_result", "content": out}])
    print(f"{tool.__name__}: result {count_tokens(out):,} tokens; in view {len(seen)} "
          f"of 3 messages, {message_tokens(seen):,} tokens\n  answer: {reader(seen)}")
