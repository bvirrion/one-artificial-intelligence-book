"""Exercise 3: what a call costs in tokens. The rule's and the always-call rule's episodes on 600 held-out tasks: ids
per episode by task, and the totals a budget would see.

    python exercises/budget.py
"""
from collections import defaultdict

from lab.chat import load_tokenizer
from lab.tool_env import ToolEnv, record_episodes, rule_policy, trajectory

tok = load_tokenizer()
print("rule     task          ids per episode   calls per episode")
total = {}
for rule in ("rule", "always"):
    env = ToolEnv(split="test")
    by = defaultdict(lambda: [0, 0, 0])
    for i, messages in enumerate(record_episodes(env, rule_policy(env, rule), 600, seed=10**6)):
        f = by[env.draw(10**6 + i).family]
        f[0] += 1
        f[1] += len(trajectory(tok, messages)[0])
        f[2] += sum(m["role"] == "tool_call" for m in messages)
    for family in ("sum", "small"):
        n, ids, calls = by[family]
        print(f"{rule:<9}{family:<14}{ids / n:>15.1f}{calls / n:>20.2f}")
    total[rule] = (sum(v[1] for v in by.values()) / 600, sum(v[2] for v in by.values()) / 600)
for rule, (ids, calls) in total.items():
    print(f"{rule:<9}all tasks: {ids:.1f} ids and {calls:.2f} calls per episode")
print(f"the always rule writes {total['always'][0] / total['rule'][0] - 1:.0%} more ids per episode")
