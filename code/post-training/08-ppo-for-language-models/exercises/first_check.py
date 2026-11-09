"""Exercise 2: a check to run before the first update of every batch, tried on three ways of computing the ratio."""
import random

import torch
from lab.pocket import PocketTokenizer, problem, sft_model
from lab.rl_llm import logp_of_rollout
from lab.rollouts import sample_rollouts

tok = PocketTokenizer()
policy = sft_model(seed=2)
rng = random.Random(5)
prompts = [tok.encode(problem(rng)[2]) for _ in range(64)]


def late(model, rollout, temperature=1.0, forbid=()):
    x = torch.cat([rollout.prompts, rollout.actions], dim=1)
    logits = model(x)[:, rollout.prompts.shape[1]:] / temperature
    logits[..., list(forbid)] = float("-inf")
    return logits.log_softmax(-1).gather(2, rollout.actions[..., None])[..., 0]


def check(rollout, recompute, tol: float = 1e-4) -> str:
    """Recorded against recomputed log-probabilities on the mask: the largest gap, and pass or fail."""
    with torch.no_grad():
        gap = ((recompute(rollout) - rollout.logp).abs() * rollout.mask).max().item()
    return f"largest gap {gap:.2e}: {'pass' if gap < tol else 'FAIL'}"


ro1 = sample_rollouts(policy, prompts, 12, stop=tok.stop, seed=6, forbid=[tok.pad])
ro7 = sample_rollouts(policy, prompts, 12, temperature=0.7, stop=tok.stop, seed=6, forbid=[tok.pad])
print("right function, right temperature: ", check(ro1, lambda r: logp_of_rollout(policy, r, 1.0, [tok.pad])))
print("sampled at 0.7, recomputed at 1.0: ", check(ro7, lambda r: logp_of_rollout(policy, r, 1.0, [tok.pad])))
print("one position late:                 ", check(ro1, lambda r: late(policy, r, 1.0, [tok.pad])))
print("pad not forbidden:                 ", check(ro1, lambda r: logp_of_rollout(policy, r, 1.0)))
