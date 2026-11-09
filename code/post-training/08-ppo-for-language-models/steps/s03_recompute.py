import random

import torch
from lab.pocket import PocketTokenizer, problem, sft_model
from lab.rl_llm import logp_of_rollout
from lab.rl_ppo import clipped_policy_loss
from lab.rollouts import sample_rollouts

tok = PocketTokenizer()
policy = sft_model(seed=2)
rng = random.Random(5)
prompts = [tok.encode(problem(rng)[2]) for _ in range(64)]
for sampled_at, recomputed_at in ((1.0, 1.0), (0.7, 0.7), (0.7, 1.0)):
    ro = sample_rollouts(policy, prompts, 12, temperature=sampled_at, stop=tok.stop, seed=6,
                         forbid=[tok.pad])
    with torch.no_grad():
        new = logp_of_rollout(policy, ro, temperature=recomputed_at, forbid=[tok.pad])
    gap = ((new - ro.logp).abs() * ro.mask).max().item()
    _, approx_kl, clip_fraction = clipped_policy_loss(new, ro.logp, torch.ones_like(new),
                                                      mask=ro.mask)
    print(f"sampled at {sampled_at}, recomputed at {recomputed_at}: largest gap {gap:.2e}, "
          f"approx KL {approx_kl:.4f}, clip fraction {clip_fraction:.3f}")
