"""Exercises 4 and 8: every batch's gradient written as a sum of its replies' own gradients, so that any baseline
is a weighting of the same 64 vectors. Noise to signal over 30 batches of the seed policy (seed 1), for no
baseline, the group's mean, the mean reward and the constant baseline of least variance as constants, and a
leave-one-out baseline that weights the other replies by the squared size of their gradients."""
import torch
from lab.reasoning import TOK, add_tasks, flat_grad, sample_group, trained
from lab.rl_llm import logp_of_rollout, subset

K = 4
model = trained("mixed", 3, updates=1500, seed=1)
batches = []
for draw in range(100, 130):
    tasks = add_tasks(16, 3, seed=draw, split="train")
    ro, rewards, _ = sample_group(model, tasks, k=K, seed=draw)
    grads = []
    for i in range(len(rewards)):
        one = subset(ro, [i])
        model.zero_grad()
        (logp_of_rollout(model, one, 1.0, [TOK.pad]) * one.mask).sum().backward()
        grads.append(flat_grad(model).double())
    batches.append((torch.tensor(rewards, dtype=torch.double), torch.stack(grads)))


def weighted_loo(r, g):
    w = g.pow(2).sum(1).view(-1, K)  # each reply's squared gradient norm
    rw = (r.view(-1, K) * w)
    return ((rw.sum(1, keepdim=True) - rw) / (w.sum(1, keepdim=True) - w)).view(-1)


baselines = {"none": lambda r, g: 0.0 * r,
             "group mean": lambda r, g: r.view(-1, K).mean(1).repeat_interleave(K),
             "constant 0.719": lambda r, g: 0.719 + 0.0 * r,
             "constant 0.282": lambda r, g: 0.282 + 0.0 * r,
             "weighted leave-one-out": weighted_loo}
for name, baseline in baselines.items():
    est = torch.stack([((r - baseline(r, g))[:, None] * g).mean(0) for r, g in batches])
    variance = est.var(0).sum().item()
    signal = est.mean(0).pow(2).sum().item() - variance / len(batches)
    print(f"{name:24s} noise to signal {variance / signal:5.1f}   signal {signal:6.2f}")
