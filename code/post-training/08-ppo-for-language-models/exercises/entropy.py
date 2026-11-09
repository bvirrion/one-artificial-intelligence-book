"""Exercise 5: how uncertain each decision of a reply is: the supervised model's entropy at every masked decision of
300 sampled replies, by the kind of token chosen."""
import random

import torch
from lab.pocket import PocketTokenizer, problem, sft_model
from lab.rollouts import sample_rollouts

tok = PocketTokenizer()
policy = sft_model(seed=2)
rng = random.Random(8)
ro = sample_rollouts(policy, [tok.encode(problem(rng)[2]) for _ in range(300)], 12, stop=tok.stop, seed=8,
                     forbid=[tok.pad])
with torch.no_grad():
    x = torch.cat([ro.prompts, ro.actions], dim=1)[:, :-1]
    logits = policy(x)[:, ro.prompts.shape[1] - 1:]
    logits[..., tok.pad] = float("-inf")
    p = logits.softmax(-1)
    entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
groups = {}
for row, ent, mask in zip(ro.actions.tolist(), entropy.tolist(), ro.mask.tolist(), strict=True):
    for t, (a, h, m) in enumerate(zip(row, ent, mask, strict=True)):
        if not m:
            continue
        kind = "stop" if a == tok.stop else "first" if t == 0 else "digit" if tok.chars[a].isdigit() else "polite"
        groups.setdefault(kind, []).append(h)
total = sum(sum(v) for v in groups.values())
for kind, hs in groups.items():
    share = sum(hs) / total
    print(f"{kind:<7} {len(hs):5d} decisions  mean entropy {sum(hs) / len(hs):.3f} nats  share of all {share:.2f}")
print(f"decisions per reply {ro.mask.sum(1).float().mean():.2f}; entropy per reply {total / 300:.3f} nats")
