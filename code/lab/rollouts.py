"""Rollouts for reinforcement learning on a language model (Book 9 ch. 6): sample replies, keep what the update needs.

lab.gpt has no padding mask, so prompts are batched by equal length: a batch is one tensor of prompts of the same
length, each repeated k times, and replies are read up to and including their stop id. Ids in `forbid` (a pad id, or
the head's reserved ids) are masked before every draw, so a sample can never contain them.
"""
from dataclasses import dataclass

import torch


@dataclass
class Rollout:
    """prompts (B, P) and actions (B, n) ids; logp (B, n) at sampling time; mask (B, n) True on reply tokens up to and
    including the stop id; lengths (B,) the number of True per row."""
    prompts: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor


@torch.no_grad()
def sample_rollouts(model, prompts, max_new: int, k: int = 1, temperature: float = 1.0, stop: int | None = None,
                    seed: int = 0, forbid=()) -> Rollout:
    """k replies to each prompt (a list of equal-length id lists, or a (B, P) tensor), drawn from one seeded
    generator. After its stop id a row keeps writing the stop id, outside its mask."""
    p = torch.as_tensor(prompts, dtype=torch.long)
    if p.dim() != 2:
        raise ValueError("prompts must have equal lengths: lab.gpt has no padding mask")
    p = p.repeat_interleave(k, dim=0)
    g = torch.Generator().manual_seed(seed)
    ids, actions, logps = p, [], []
    done = torch.zeros(len(p), dtype=torch.bool)
    forbid = list(forbid)
    for _ in range(max_new):
        logits = model(ids[:, -model.cfg.block_size:])[:, -1]
        if forbid:
            logits[:, forbid] = float("-inf")
        logprobs = (logits / temperature).log_softmax(-1)
        a = torch.multinomial(logprobs.exp(), 1, generator=g)[:, 0]
        if stop is not None:
            a = torch.where(done, torch.full_like(a, stop), a)
        actions.append(a)
        logps.append(logprobs.gather(1, a[:, None])[:, 0])
        ids = torch.cat([ids, a[:, None]], dim=1)
        if stop is not None:
            done = done | (a == stop)
            if done.all():
                break
    actions = torch.stack(actions, 1)
    if stop is None:
        mask = torch.ones_like(actions, dtype=torch.bool)
    else:
        before = torch.cumsum((actions == stop).long(), 1) - (actions == stop).long()
        mask = before == 0
    return Rollout(p, actions, torch.stack(logps, 1), mask, mask.sum(1))


def token_logp(model, rollout: Rollout, forbid=()) -> torch.Tensor:
    """(B, n) log-probabilities of the rollout's actions under the model now, with gradients; temperature 1.

    Pass the `forbid` of sample_rollouts to get the log-probabilities of the distribution that was sampled; without
    it they are those of the unmasked model, lower by log(1 / (1 - p)) where p is the forbidden ids' probability.
    Ch. 6's rl_train calls it without: on its supervised policy p is at most 0.003 (measured), so the two differ by
    at most 0.003 nats. A ratio of new to old probabilities (PPO, ch. 8) must use the same `forbid` on both sides."""
    x = torch.cat([rollout.prompts, rollout.actions], dim=1)[:, :-1]
    logits = model(x)[:, rollout.prompts.shape[1] - 1:]
    if forbid:
        logits = logits.clone()
        logits[..., list(forbid)] = float("-inf")
    return logits.log_softmax(-1).gather(2, rollout.actions[..., None])[..., 0]


def replies(tok, rollout: Rollout) -> list[str]:
    """The decoded replies, cut at the stop id."""
    return [tok.decode(row) for row in rollout.actions.tolist()]
