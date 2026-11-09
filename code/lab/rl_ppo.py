"""Actor-critic and PPO parts, taught in Book 4, chapters 10, 11 and 13."""

import torch


def gae(rewards, values, next_values, terminated, episode_ends, gamma=0.99, lam=0.95):
    """Generalised advantage estimates for a rollout of T steps in N environments, all T x N tensors.

    next_values[t] is V of the true next state: the final state when a time limit cut the episode.
    terminated[t] stops the bootstrap; episode_ends[t] (terminated or truncated) stops the trace.
    Returns (advantages, returns), with returns = advantages + values, the critic's targets.
    """
    deltas = rewards + gamma * (1.0 - terminated.float()) * next_values - values
    keep = gamma * lam * (1.0 - episode_ends.float())
    advantages = torch.zeros_like(deltas)
    running = torch.zeros_like(deltas[0])
    for t in range(len(deltas) - 1, -1, -1):
        running = deltas[t] + keep[t] * running
        advantages[t] = running
    return advantages, advantages + values


def clipped_policy_loss(logp_new, logp_old, advantages, clip=0.2, mask=None):
    """PPO's clipped surrogate, as a loss to minimise, on tensors of any one shape.

    mask (1 where a sample counts, 0 where it doesn't: padding, say) turns every mean into a mean over the samples kept.
    Returns (loss, approx_kl, clip_fraction); the last two are numbers to watch, computed without gradient.
    """
    mask = torch.ones_like(advantages) if mask is None else mask.float()

    def mean(x):
        return (x * mask).sum() / mask.sum()

    log_ratio = logp_new - logp_old
    ratio = torch.exp(log_ratio)
    surrogate = torch.min(ratio * advantages, torch.clamp(ratio, 1 - clip, 1 + clip) * advantages)
    with torch.no_grad():
        approx_kl = mean(ratio - 1 - log_ratio)  # KL(old || new), estimated from the old policy's samples
        clip_fraction = mean(((ratio - 1).abs() > clip).float())
    return -mean(surrogate), approx_kl.item(), clip_fraction.item()


# Book 4, chapter 13: the update, finished.
from dataclasses import dataclass  # noqa: E402  (the file grows chapter by chapter)


@dataclass
class PPOConfig:
    epochs: int = 4  # passes over the batch
    minibatches: int = 4  # each pass is shuffled and cut into this many
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5  # the norm of all gradients together is cut to this
    normalise_advantages: bool = True  # in each minibatch


def ppo_update(policy, value, batch, optimiser, cfg):
    """Several epochs of PPO on one batch: dict of tensors whose first dimension indexes samples.

    batch holds obs, actions, logp (the sampling policy's, fixed), advantages, returns, values, and an optional mask.
    policy(obs) returns a torch distribution; value(obs) a tensor, or value is None for no critic.
    Returns the means over every minibatch of the losses, the entropy, approx_kl and clip_fraction,
    and the explained variance of the values the batch was collected with.
    """
    n, totals, steps = len(batch["advantages"]), {}, 0
    params = [p for group in optimiser.param_groups for p in group["params"]]
    for _ in range(cfg.epochs):
        for idx in torch.randperm(n).chunk(cfg.minibatches):
            mb = {k: v[idx] for k, v in batch.items()}
            dist, mask = policy(mb["obs"]), mb.get("mask")
            adv = mb["advantages"]
            if cfg.normalise_advantages:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg_loss, approx_kl, clip_fraction = clipped_policy_loss(dist.log_prob(mb["actions"]), mb["logp"],
                                                                    adv, cfg.clip, mask)
            entropy = dist.entropy()
            entropy = entropy.mean() if mask is None else (entropy * mask).sum() / mask.sum()
            v_loss = torch.zeros(()) if value is None else 0.5 * ((value(mb["obs"]) - mb["returns"]) ** 2).mean()
            loss = pg_loss - cfg.entropy_coef * entropy + cfg.value_coef * v_loss
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimiser.step()
            for k, x in (("policy_loss", pg_loss.item()), ("value_loss", v_loss.item()), ("entropy", entropy.item()),
                         ("approx_kl", approx_kl), ("clip_fraction", clip_fraction)):
                totals[k] = totals.get(k, 0.0) + x
            steps += 1
    stats = {k: x / steps for k, x in totals.items()}
    if "values" in batch:  # how much of the targets' variance the critic explained before this update
        returns = batch["returns"]
        stats["explained_variance"] = (1 - (returns - batch["values"]).var() / returns.var()).item()
    return stats
