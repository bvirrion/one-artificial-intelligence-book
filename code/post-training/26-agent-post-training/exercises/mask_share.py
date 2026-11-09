"""Exercise 2: what the tool-result mask removes from the loss, over s03's 2,000 recorded episodes.

    python exercises/mask_share.py
"""
from collections import defaultdict

from lab.chat import load_tokenizer
from lab.env_kit import oracle_policy
from lab.tool_env import ToolEnv, record_episodes, trajectory

tok = load_tokenizer()
env = ToolEnv()
by = defaultdict(lambda: [0, 0, 0, 0])  # episodes, ids, in the loss with the mask, without
for i, messages in enumerate(record_episodes(env, oracle_policy(env), 2000, seed=1)):
    family = env.draw(1 + i).family
    ids, masked = trajectory(tok, messages)
    _, loose = trajectory(tok, messages, mask_results=False)
    for k, v in enumerate((1, len(ids), sum(masked), sum(loose))):
        by[family][k] += v
print("task          episodes   ids  in the loss: masked  unmasked  results' share of the unmasked loss")
for family, (n, ids, m, u) in sorted(by.items()):
    print(f"{family:<13}{n:>9}{ids / n:>6.1f}{m / n:>21.1f}{u / n:>10.1f}{(u - m) / u:>21.2f}")
tot = [sum(v[k] for v in by.values()) for k in range(4)]
print(f"all          {tot[0]:>9}{tot[1] / tot[0]:>6.1f}{tot[2] / tot[0]:>21.1f}{tot[3] / tot[0]:>10.1f}"
      f"{(tot[3] - tot[2]) / tot[3]:>21.2f}")
