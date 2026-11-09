"""Weekend problem: five dashboards of 30 token-PPO updates, each run with one fault or none, shown in a shuffled
order under the letters A to E. --reveal prints which is which."""
import copy
import random
import sys

import torch
from lab.pocket import PocketTokenizer, gold_utility, problem, sft_model
from lab.rl_llm import TokenPPO, ValueHead, logp_of_rollout, ppo_tokens
from lab.rollouts import Rollout, sample_rollouts

FAULTS = ("none", "temperature", "one position late", "mask without a stop", "value_coef 50")


def late(model, rollout, temperature=1.0, forbid=()):
    x = torch.cat([rollout.prompts, rollout.actions], dim=1)
    logits = model(x)[:, rollout.prompts.shape[1]:] / temperature
    logits[..., list(forbid)] = float("-inf")
    return logits.log_softmax(-1).gather(2, rollout.actions[..., None])[..., 0]


def dashboard(fault: str, updates: int = 30) -> list:
    tok = PocketTokenizer()
    policy = sft_model(seed=2)
    reference = copy.deepcopy(policy).requires_grad_(False)
    value = ValueHead(policy)
    opt = torch.optim.AdamW([*policy.parameters(), *value.parameters()], lr=1e-4)
    cfg = TokenPPO(value_coef=50.0 if fault == "value_coef 50" else 0.5)
    fn = late if fault == "one position late" else logp_of_rollout
    rng, rows = random.Random(4), []
    for u in range(1, updates + 1):
        prompts = [problem(rng)[2] for _ in range(16)]
        ro = sample_rollouts(policy, [tok.encode(p) for p in prompts], 12, k=4, stop=tok.stop, seed=500 + u,
                             temperature=0.7 if fault == "temperature" else 1.0, forbid=[tok.pad])
        texts = [tok.decode(r) for r in ro.actions.tolist()]
        rewards = torch.tensor([gold_utility(p, t) for p, t in zip([p for p in prompts for _ in range(4)], texts,
                                                                    strict=True)])
        if fault == "one position late":
            with torch.no_grad():
                ro = Rollout(ro.prompts, ro.actions, late(policy, ro, forbid=[tok.pad]), ro.mask, ro.lengths)
        if fault == "mask without a stop":
            ones = torch.ones_like(ro.mask)
            ro = Rollout(ro.prompts, ro.actions, ro.logp, ones, ones.sum(1))
        policy.train()
        s = ppo_tokens(policy, value, ro, rewards, opt, cfg, reference, forbid=[tok.pad], seed=u, logp_fn=fn)
        policy.eval()
        if u % 10 == 0:
            rows.append((u, rewards.mean().item(), s["approx_kl"], s["clip_fraction"], s["explained_variance"],
                         s["kl_ref"]))
    return rows


order = list(FAULTS)
random.Random(11).shuffle(order)
for letter, fault in zip("ABCDE", order, strict=True):
    print(f"dashboard {letter}: update  reward  approx KL   clip  explained var  KL to ref")
    for u, r, kl, clip, ev, ref in dashboard(fault):
        print(f"{'':12}{u:6d}  {r:6.3f}  {kl:9.4f}  {clip:5.3f}  {ev:13.2f}  {ref:9.3f}")
if "--reveal" in sys.argv:
    print("A to E:", ", ".join(order))
