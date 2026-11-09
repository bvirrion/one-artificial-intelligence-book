"""Exercise 4: how steady is the update's direction? Gradients of 20 independent batches on the supervised model of
seed 2, with and without the per-prompt baseline, and the mean cosine between them."""
import itertools
import random

import torch
from lab.pocket import PocketTokenizer, problem, reward_model, sample_replies, sft_model
from lab.preference import rewards
from lab.rollouts import token_logp

tok = PocketTokenizer()
policy, rm = sft_model(seed=2), reward_model(seed=2)
rng = random.Random(3)
grads = {True: [], False: []}
for batch in range(20):
    prompts = [problem(rng)[2] for _ in range(16)]
    texts, ro = sample_replies(policy, tok, prompts, k=4, seed=500 + batch)
    r = rewards(rm, tok, [p for p in prompts for _ in range(4)], texts).view(16, 4)
    for baseline in (True, False):
        advantage = (r - r.mean(1, keepdim=True) if baseline else r).view(-1)
        policy.zero_grad()
        (-((token_logp(policy, ro) * ro.mask).sum(1) * advantage).mean()).backward()
        grads[baseline].append(torch.cat([p.grad.flatten() for p in policy.parameters()]))
cos = torch.nn.functional.cosine_similarity
for baseline in (True, False):
    pairs = [cos(a, b, dim=0).item() for a, b in itertools.combinations(grads[baseline], 2)]
    norm = sum(g.norm().item() for g in grads[baseline]) / 20
    print(f"baseline {baseline!s:5}: mean cosine between batches {sum(pairs) / len(pairs):.3f}, mean norm {norm:.1f}")
same = [cos(a, b, dim=0).item() for a, b in zip(grads[True], grads[False], strict=True)]
print(f"cosine between the two gradients of the same batch: mean {sum(same) / 20:.3f}")
mean = {b: torch.stack(g).mean(0) for b, g in grads.items()}
print(f"cosine between the two mean gradients: {cos(mean[True], mean[False], dim=0).item():.3f}")
