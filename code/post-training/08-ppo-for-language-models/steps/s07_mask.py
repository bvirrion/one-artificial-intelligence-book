import copy
import random

import torch
from lab.pocket import PocketTokenizer, evaluate, gold_utility, problem, sft_model
from lab.rl_llm import TokenPPO, ValueHead, ppo_tokens
from lab.rollouts import Rollout, sample_rollouts

tok = PocketTokenizer()
policy = sft_model(seed=2)
# frozen: the KL is measured against it
reference = copy.deepcopy(policy).requires_grad_(False)
value = ValueHead(policy, shared=True)  # one linear map on the policy's features
opt = torch.optim.AdamW([*policy.parameters(), *value.parameters()], lr=1e-4)
# 4 epochs of 4 minibatches, clip 0.2, gamma 1, lambda 0.95, no KL penalty yet
cfg = TokenPPO()
rng = random.Random(1)
print("update  reward  approx KL   clip  KL to ref |  gold  right")
print("     0                                    | "
      f"{evaluate(policy, None, tok)['gold']:5.2f}  "
      f"{evaluate(policy, None, tok)['task']:5.2f}")
for u in range(1, 41):
    prompts = [problem(rng)[2] for _ in range(16)]
    ro = sample_rollouts(policy, [tok.encode(p) for p in prompts], 12, k=4, temperature=1.0,
                         stop=tok.stop,
                         seed=u, forbid=[tok.pad])
    pairs = zip([p for p in prompts for _ in range(4)],
                [tok.decode(r) for r in ro.actions.tolist()], strict=True)
    # the reward is a program here
    rewards = torch.tensor([gold_utility(p, r) for p, r in pairs])
    everything = torch.ones_like(ro.mask)  # the bug: the mask forgets where each reply stopped
    ro = Rollout(ro.prompts, ro.actions, ro.logp, everything, everything.sum(1))
    policy.train()
    stats = ppo_tokens(policy, value, ro, rewards, opt, cfg, reference, forbid=[tok.pad],
                       seed=u)
    policy.eval()
    if u % 10 == 0:
        ev = evaluate(policy, None, tok)
        print(f"{u:6d}  {rewards.mean():6.3f}  {stats['approx_kl']:9.4f}  "
              f"{stats['clip_fraction']:5.3f}"
              f"  {stats['kl_ref']:9.3f} | {ev['gold']:5.2f}  {ev['task']:5.2f}")
