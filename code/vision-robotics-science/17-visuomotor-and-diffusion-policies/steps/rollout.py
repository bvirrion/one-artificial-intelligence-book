"""Ch. 17's test of a policy: one task per seed, run in lockstep so that the policy answers
for all of them at once.

    evaluate(policy, seeds, execute=1, ensemble=False, steps=None, moved=False, seed=0)
        -> Rollout(success, hit, block (final x), actions (n, 50, 2), seconds per query)
    switches(actions) -> how often the vertical speed changes sign, per episode
    Clipped(policy, steps, clip=1.5) -> the policy sampled by DDIM, its x0 estimate clipped
"""
import time
from typing import NamedTuple

import numpy as np
import torch
from lab import diffusion
from pushtask import SPEED, STEPS, Task


class Rollout(NamedTuple):
    success: np.ndarray
    hit: np.ndarray
    block: np.ndarray
    actions: np.ndarray
    query_seconds: float


def evaluate(policy, seeds, execute=1, ensemble=False, steps=None, moved=False, seed=0):
    """execute: actions of each chunk used before the next query; ensemble: query every
    decision and average every chunk that covers it, the i-th oldest weighted exp(-0.1 i)
    as in ACT; moved: the block jumps 5 cm right after 1 s."""
    tasks, g = [Task(s) for s in seeds], torch.Generator().manual_seed(seed)
    queue, taken = [[] for _ in tasks], np.zeros((len(tasks), STEPS, 2))
    spent, queries = 0.0, 0
    for k in range(STEPS):
        if moved and k == 10:
            for t in tasks:
                t.scene.block_x += 0.05
        if ensemble or k % execute == 0:
            obs = [t.observe() for t in tasks]
            begin = time.perf_counter()
            images, states = np.stack([o[0] for o in obs]), np.stack([o[1] for o in obs])
            plan = policy.chunk(images, states, g, steps)
            spent, queries = spent + time.perf_counter() - begin, queries + 1
            for q, p in zip(queue, plan, strict=True):
                q.append((k, p))
        for i, (t, q) in enumerate(zip(tasks, queue, strict=True)):
            if ensemble:
                live = [p[k - k0] for k0, p in q if k - k0 < policy.horizon]   # oldest first
                w = np.exp(-0.1 * np.arange(len(live)))
                v = sum(wi * a for wi, a in zip(w, live, strict=True)) / w.sum()
            else:
                k0, p = q[-1]
                v = p[k - k0]
            taken[i, k] = v
            t.act(v)
    return Rollout(np.array([t.success() for t in tasks]), np.array([t.hit for t in tasks]),
                   np.array([t.scene.block_x for t in tasks]), taken,
                   spent / (queries * len(tasks)))


def switches(actions, threshold=0.05):
    """Sign changes of the vertical speed, ignoring speeds below threshold, per episode."""
    out = []
    for a in actions[:, :, 1]:
        s = np.sign(a[np.abs(a) > threshold])
        out.append(int(np.sum(s[1:] != s[:-1])))
    return np.array(out)


class Clipped:
    """A diffusion policy sampled by DDIM in `steps` steps, with its estimate of the clean
    chunk clipped to [-clip, clip] (in units of SPEED) at every step."""

    def __init__(self, policy, steps, clip=1.5):
        self.policy, self.steps, self.clip, self.horizon = policy, steps, clip, policy.horizon

    def chunk(self, images, states, generator, steps=None):
        p = self.policy
        with torch.no_grad():
            f = p.encoder(torch.as_tensor(images), torch.as_tensor(states))
            y = diffusion.ddim_sample(p.denoiser, p.schedule, (len(f), 2 * p.horizon),
                                      generator, steps=self.steps, cond=f, clip_x0=self.clip)
        return (y.clamp(-1.5, 1.5) * SPEED).reshape(len(f), p.horizon, 2).numpy()
