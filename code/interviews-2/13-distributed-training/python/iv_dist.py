"""Exact mechanics behind the answers of Book 21, chapter 13: collective bytes and the latency-bandwidth model,
sharding memory, pipeline bubbles, communication per layer, failure rates at scale and checkpoint overheads with
lab.clustersim (exact formula and seeded simulation), stragglers simulated with seeds, and floating-point sums whose
value depends on the reduction order."""
import math

import numpy as np
import torch
from lab import clustersim as cs

GB = 1e9


def ring_bytes(size, ranks):
    """Bytes each rank sends in a ring all-reduce of `size` bytes."""
    return 2 * (ranks - 1) / ranks * size


def ring_time(size, ranks, alpha, bandwidth):
    """Latency-bandwidth time of a ring all-reduce: 2 (P - 1) steps of latency alpha and the ring's bytes."""
    return 2 * (ranks - 1) * alpha + ring_bytes(size, ranks) / bandwidth


def zero_memory(params, ranks):
    """Bytes per rank for weights (bf16, 2), gradients (bf16, 2) and optimiser state (fp32 master and two moments,
    12) under plain data parallelism and the three sharding stages."""
    return {"ddp": 16 * params, "stage 1": (4 + 12 / ranks) * params,
            "stage 2": (2 + 14 / ranks) * params, "stage 3": 16 / ranks * params}


def bubble(stages, micro, virtual=1):
    """Idle share of a pipeline schedule: (p - 1) / (v m + p - 1)."""
    return (stages - 1) / (virtual * micro + stages - 1)


def mtbf_job(gpus, mtbf_gpu):
    return mtbf_gpu / gpus


def checkpoint_bytes(params):
    """bf16 weights, fp32 master weights and two fp32 moments."""
    return 14 * params


def overheads(save_h, mtbf_h, restart_h):
    """Young's interval, its first-order overhead with restarts, and the exact overhead of lab.clustersim."""
    tau = math.sqrt(2 * save_h * mtbf_h)
    approx = save_h / tau + (tau / 2 + restart_h) / mtbf_h
    return tau, approx, cs.exact_overhead(tau, save_h, mtbf_h, restart_h)


def simulated_overhead(gpus=16_384, mtbf_gpu=50_000.0, work=1_000.0, save=84 / 3600, restart=0.25, policy=None,
                       local=None, seed=0):
    """Seeded lab.clustersim run of one job; returns the overhead, the stops and the hours redone."""
    machines = cs.Machines(n=gpus, mean=mtbf_gpu)
    job = cs.Job(work=work, save=save, restart=restart, local=local or 0.0)
    pol = policy or cs.young(save, mtbf_gpu / gpus)
    r = cs.simulate(machines, job, pol, seed=seed)
    return r.overhead, r.stops, r.redone


def stragglers(ranks=4096, mean=1.0, sd=0.03, steps=2000, slow=None, seed=0):
    """Synchronous steps: each rank's compute time is normal; the step waits for the slowest. `slow` = (count,
    factor) makes some ranks that much slower. Mean step time and the share of the slowest rank's time lost."""
    rng = np.random.default_rng(seed)
    t = rng.normal(mean, sd, (steps, ranks))
    if slow:
        t[:, : slow[0]] *= slow[1]
    step = t.max(1)
    return float(step.mean()), float(1 - mean / step.mean())


def hierarchical(size, nodes, per_node, intra_bw, inter_bw, alpha=0.0):
    """Flat ring over all GPUs at the inter-node bandwidth against a hierarchical all-reduce: reduce-scatter in the
    node, all-reduce of 1/per_node of the data across nodes, all-gather in the node."""
    p = nodes * per_node
    flat = ring_time(size, p, alpha, inter_bw)
    intra = 2 * (per_node - 1) / per_node * size / intra_bw
    inter = ring_time(size / per_node, nodes, alpha, inter_bw)
    return flat, intra + inter


def reduction_orders(n=1024, seed=0):
    """Sum n seeded gradient values in fp32 and in bf16 in three orders. Returns the largest relative spread of the
    fp32 sums and of the bf16 sums across orders, and the bf16 sums' error against a float64 reference."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=g, dtype=torch.float64) * 1e-3 + 2e-4
    ref = float(x.sum())
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        sums = []
        for order in (torch.arange(n), torch.arange(n).flip(0), torch.randperm(n, generator=g)):
            acc = torch.zeros((), dtype=dtype)
            for v in x[order].to(dtype):
                acc = acc + v
            sums.append(float(acc))
        spread, error = (max(sums) - min(sums)) / abs(ref), max(abs(s - ref) for s in sums) / abs(ref)
        out[str(dtype).split(".")[-1]] = (sums, spread, error)
    return ref, out


def tree_sum_bf16(n=1024, seed=0, ranks=(8, 64)):
    """The same values summed in bf16 by pairwise reduction within groups of `ranks`, as a world size changes."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(n, generator=g, dtype=torch.float64) * 1e-3 + 2e-4)
    out = {}
    for r in ranks:
        parts = x.reshape(r, -1).to(torch.bfloat16)
        local = torch.zeros(r, dtype=torch.bfloat16)
        for j in range(parts.shape[1]):
            local = local + parts[:, j]
        out[r] = float(local.sum(dtype=torch.float32))
    return float(x.sum()), out


def simulated_breakdown(gpus=16_384, mtbf_gpu=50_000.0, work=1_000.0, save=84 / 3600, restart=0.25, hard=1.0,
                        policy=None, local=0.0, seed=0):
    """Seeded lab.clustersim run: the overhead and its parts in hours (saving, redone, restarting) and the stops."""
    machines = cs.Machines(n=gpus, mean=mtbf_gpu, hard=hard)
    job = cs.Job(work=work, save=save, restart=restart, local=local)
    r = cs.simulate(machines, job, policy or cs.young(save, mtbf_gpu / gpus), seed=seed)
    return {"overhead": r.overhead, "saving": r.saving, "redone": r.redone, "restarting": r.restarting,
            "stops": r.stops}


def moe_drops(experts=64, tokens=16_384, k=2, factors=(1.0, 1.25, 2.0), skew=0.0, batches=200, seed=0):
    """Share of token-expert assignments dropped at each capacity factor. Expert popularity is the softmax of seeded
    normal logits with standard deviation `skew` (0: uniform), fixed for the run; each batch draws k * tokens
    assignments from it. Capacity per expert is factor * k * tokens / experts."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, skew, experts) if skew else np.zeros(experts)
    p = np.exp(logits) / np.exp(logits).sum()
    loads = rng.multinomial(k * tokens, p, size=batches)
    out = {}
    for f in factors:
        cap = math.floor(f * k * tokens / experts)
        out[f] = float(np.maximum(loads - cap, 0).sum() / (k * tokens * batches))
    return out, float(p.max() * experts)


def straggler_mix(ranks=4096, sd=0.03, pause_p=1e-4, pause=0.5, steps=4000, drop=0, seed=0):
    """Step time with normal jitter and rare pauses, waiting for all ranks or for all but the `drop` slowest."""
    rng = np.random.default_rng(seed)
    t = rng.normal(1.0, sd, (steps, ranks)) + pause * (rng.random((steps, ranks)) < pause_p)
    t.sort(axis=1)
    return float(t[:, ranks - 1 - drop].mean())


def pipeline_step(stage_costs, micro):
    """Step time of a pipeline whose stages cost `stage_costs` per microbatch: (m + p - 1) times the slowest."""
    return (micro + len(stage_costs) - 1) * max(stage_costs)


def critical_batch(batch, noise):
    """Steps and examples relative to their minima: S / S_min = 1 + B_noise / B, E / E_min = 1 + B / B_noise."""
    return 1 + noise / batch, 1 + batch / noise


def mfu(params, tokens, seconds, gpus, peak, flops_per_param_token=6):
    return flops_per_param_token * params * tokens / seconds / (gpus * peak)


def world_size_fp32(n=1024, seed=0, ranks=(8, 64)):
    """The same values summed in fp32, per rank and then across ranks, for two world sizes."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(n, generator=g, dtype=torch.float64) * 1e-3 + 2e-4).float()
    return {r: float(x.reshape(r, -1).sum(1).sum()) for r in ranks}
