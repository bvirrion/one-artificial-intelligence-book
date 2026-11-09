"""Exercise 7: routing to cached state. s05's chat trace over several replicas, each with its own unlimited cache:
round robin, routing by the hash of the first block (the system prompt), and by the session. Prompt tokens found, and
the work of the busiest replica (tokens it computes) over the mean."""
from _traces import BLOCK, chat, leading, tokens

trace = chat()
POLICIES = {
    "round robin": lambda i, r, n: i % n,
    "first block": lambda i, r, n: r.prefix[0] % n,
    "session": lambda i, r, n: r.session % n,
}
print("replicas  routing       found  busiest / mean")
for n in (2, 4, 8):
    for name, route in POLICIES.items():
        stored, found, work = [set() for _ in range(n)], 0, [0] * n
        for i, r in enumerate(trace):
            k = route(i, r, n)
            run = leading(r.prefix, stored[k].__contains__) * BLOCK
            found, work[k] = found + run, work[k] + r.prompt - run
            stored[k].update(r.prefix)
        print(f"{n:8}  {name:12} {found / tokens(trace):6.1%} {max(work) * n / sum(work):15.2f}")
