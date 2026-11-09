import copy
import random

import torch
from lab.pocket import PocketTokenizer, problem, sft_model
from lab.rl_llm import kl_to_reference, logp_of_rollout
from lab.rollouts import sample_rollouts

tok = PocketTokenizer()
rng = random.Random(3)
prompts = [tok.encode(problem(rng)[2]) for _ in range(16)]


def two_steps(policy, reference, retain):
    """Two KL-penalised steps on one batch, the reference's log-probabilities computed once,
    outside the loop."""
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    ro = sample_rollouts(policy, prompts, 12, k=4, stop=tok.stop, seed=1, forbid=[tok.pad])
    ref = logp_of_rollout(reference, ro, forbid=[tok.pad])
    for _ in range(2):
        new = logp_of_rollout(policy, ro, forbid=[tok.pad])
        loss = -(new * ro.mask).sum() / ro.mask.sum() + 0.1 * ((new - ref)
                                                               * ro.mask).sum() / ro.mask.sum()
        opt.zero_grad()
        loss.backward(retain_graph=retain)
        opt.step()
    return kl_to_reference(policy, reference, ro, forbid=[tok.pad]).mean().item()


for name, retain in (("the reference is the policy", False),
                     ("the same, with retain_graph=True", True)):
    policy = sft_model(seed=2)
    try:
        two_steps(policy, policy, retain)
    except RuntimeError as e:
        print(f"{name}: RuntimeError: {str(e).split(' (')[0].split(': [')[0]}")
policy = sft_model(seed=2)
frozen = copy.deepcopy(policy).requires_grad_(False)
print("a frozen copy: two steps run, KL to the reference "
      f"{two_steps(policy, frozen, False):.4f}")
