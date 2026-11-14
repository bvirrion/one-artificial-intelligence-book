from collections import defaultdict

from cascade import answers
from traffic import traffic

tasks = traffic(3000, seed=1)  # generated and seeded here: nothing downloaded
small, big = answers(tasks)
print(f"{len(tasks)} requests, {len(big)} distinct")
print("ASSISTANT at the assumed $3 and $15 a million input and output tokens")
cost, tokens_in, tokens_out = defaultdict(float), defaultdict(int), defaultdict(int)
for t in tasks:
    a = big[t.prompt]
    cost[t.family] += a["cost"]
    tokens_in[t.family] += a["usage"].input_tokens
    tokens_out[t.family] += a["usage"].output_tokens
total = sum(cost.values())
print(f"the bill: ${total * 1e6 / len(tasks):.2f} a million requests")
print("kind          requests  input tok  output tok  share of the bill")
for f in sorted(cost, key=cost.get, reverse=True):
    n = sum(t.family == f for t in tasks)
    print(f"{f:13} {n:8} {tokens_in[f] / n:10.1f} {tokens_out[f] / n:11.1f}"
          f" {cost[f] / total:13.3f}")
paid_in = sum(tokens_in.values()) * 3.0 / 1e6
print(f"input tokens are {paid_in / total:.3f} of the bill, output tokens the rest")
