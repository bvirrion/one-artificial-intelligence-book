"""Step-time models, as Book 7 ch. 24 builds them: a step as a list of operators, each priced on a roofline with a
fixed cost per call, plus communication, overlap and the pipeline's bubble.

    from lab.perfmodel import Op, Hardware, gpt_ops, overlapped, bubble_fraction
    hw = Hardware("laptop core", 151.1e9, 24.0e9, op_overhead=20e-6, utilisation=0.5)
    ops = gpt_ops(cfg, B=16, T=64)                    # lab.gpt's training step: forward, backward, AdamW
    hw.compute_time(ops)                              # seconds: sum of count * (roofline time + op_overhead)
    ring_all_reduce(nbytes, ranks, alpha, bandwidth)  # Book 8's latency-bandwidth cost of a ring all-reduce
    netsim_ring(net, order, nbytes)                   # the same ring priced by lab.netsim on a topology
    overlapped(compute, comm, overlap=0.8)            # compute + comm - overlap * min(compute, comm)
    bubble_fraction(stages, microbatches)             # (K - 1) / (M + K - 1) of a pipeline's time is idle
    megatron_flops(B, s, layers, h, V)                # Narayanan et al. 2021, equation (3)
    sensitivity(f, base, spread=0.25)                 # each input moved down and up alone: {name: (low, high)}

What is modelled. An operator's time is the larger of its arithmetic at peak_flops * utilisation and its traffic at
the memory bandwidth, plus op_overhead per call (dispatch, launch, Python), as if nothing else ran. A step's compute
is the sum of its operators. Communication is either the latency-bandwidth formula or a lab.netsim run, and overlap
is one number between 0 (communication after compute) and 1 (hidden behind it as far as it can be). A pipeline of K
stages and M microbatches takes M + K - 1 stage times.

What is not. Caches (the bytes are the caller's choice: gpt_ops counts each tensor read or written once per operator,
in the dtype given), kernel fusion, memory allocation, stragglers, a varying utilisation across operator shapes, and
anything a measurement would show that the counts do not. gpt_ops follows lab.gpt's layout and lab.accounting's FLOP
rules, plus a cross-entropy of 4 FLOPs per logit that lab.accounting leaves out; a backward pass is counted as twice
the forward's FLOPs and bytes, and the optimiser as AdamW's traffic. Nothing here measures anything; a chapter that
uses it names the tier of every number it feeds in.
"""
from dataclasses import dataclass, replace
from math import log2

from lab.accounting import parameters
from lab.netsim import Flow, run_phases


@dataclass(frozen=True)
class Op:
    """One operator: FLOPs and bytes of one call, and how many calls the step makes."""
    name: str
    flops: float
    nbytes: float
    count: int = 1


@dataclass(frozen=True)
class Hardware:
    """A processor reduced to a roofline, the share of its peak the arithmetic reaches, and a cost per call."""
    name: str
    peak_flops: float
    bandwidth: float
    op_overhead: float = 0.0
    utilisation: float = 1.0

    def op_time(self, op):
        flops_s = self.peak_flops * self.utilisation
        return op.count * (max(op.flops / flops_s, op.nbytes / self.bandwidth) + self.op_overhead)

    def compute_time(self, ops):
        return sum(self.op_time(op) for op in ops)

    def with_(self, **changes):
        """A copy with some fields changed: hw.with_(utilisation=0.4)."""
        return replace(self, **changes)


def calls(ops):
    """Operator calls in a step: what op_overhead multiplies."""
    return sum(op.count for op in ops)


def _forward_ops(cfg, B, T, w):
    d, ff, h, V = cfg.d, cfg.ff_mult * cfg.d, cfg.heads, cfg.vocab_size
    BT = B * T

    def mm(name, m, k, n, bias=False):  # (m, k) @ (k, n), weights read once
        return Op(name, 2 * m * k * n + (m * n if bias else 0), w * (m * k + k * n + m * n))

    def ew(name, elements, flops_each, tensors):  # elementwise: `tensors` tensors of that size read or written
        return Op(name, flops_each * elements, w * tensors * elements)

    layer = [
        ew("layer norm", BT * d, 7, 2),
        mm("query, key, value", BT, d, 3 * d),
        Op("scores", 2 * B * h * T * T * cfg.head_d + B * h * T * T, w * (2 * BT * d + B * h * T * T)),
        ew("softmax", B * h * T * T, 3, 2),
        Op("weights times values", 2 * B * h * T * T * cfg.head_d, w * (B * h * T * T + 2 * BT * d)),
        mm("out", BT, d, d),
        ew("residual", BT * d, 1, 3),
        ew("layer norm", BT * d, 7, 2),
        mm("linear up", BT, d, ff, bias=True),
        ew("GELU", BT * ff, 1, 2),
        mm("linear down", BT, ff, d, bias=True),
        ew("residual", BT * d, 1, 3),
    ]
    ops = [ew("embeddings", BT * d, 1, 3)]
    ops += [replace(op, count=cfg.layers) for op in layer]
    ops += [ew("final norm", BT * d, 7, 2), mm("head", BT, d, V), ew("cross-entropy", BT * V, 4, 2)]
    return ops


def gpt_ops(cfg, B, T, dtype_bytes=4, train=True):
    """lab.gpt's step as operators: the forward; with train, a backward of twice its FLOPs and bytes, and AdamW."""
    forward = _forward_ops(cfg, B, T, dtype_bytes)
    if not train:
        return forward
    backward = [Op(op.name + ", backward", 2 * op.flops, 2 * op.nbytes, op.count) for op in forward]
    P = parameters(cfg)["total"]
    tensors = 2 * cfg.layers * 6 + 4  # parameter tensors of lab.gpt: AdamW makes a few calls for each
    adamw = Op("AdamW", 10 * P / tensors, 7 * dtype_bytes * P / tensors, tensors)
    return forward + backward + [adamw]


def fit_overhead(steps, measured, hw):
    """The op_overhead that best fits measured seconds of steps (lists of Ops), by least squares, given the rest."""
    no_cost = hw.with_(op_overhead=0.0)
    xs = [calls(ops) for ops in steps]
    rs = [m - no_cost.compute_time(ops) for ops, m in zip(steps, measured, strict=True)]
    return sum(x * r for x, r in zip(xs, rs, strict=True)) / sum(x * x for x in xs)


def ring_all_reduce(nbytes, ranks, alpha, bandwidth):
    """Book 8's ring all-reduce: 2 (P - 1) steps of nbytes / P, each alpha + its bytes at the bandwidth."""
    if ranks < 2:
        return 0.0
    return 2 * (ranks - 1) * (alpha + nbytes / ranks / bandwidth)


def tree_all_reduce(nbytes, ranks, alpha, bandwidth):
    """A binomial reduce then broadcast: 2 ceil(log2 P) whole messages."""
    if ranks < 2:
        return 0.0
    return 2 * -int(-log2(ranks) // 1) * (alpha + nbytes / bandwidth)


def netsim_ring(net, order, nbytes, route=None):
    """A ring all-reduce of nbytes over the hosts in `order`, priced by lab.netsim: 2 (P - 1) phases of one step."""
    P = len(order)
    if P < 2:
        return 0.0

    def flow(a, b):
        return Flow(a, b, nbytes / P, path=route(a, b) if route else None)

    one, _ = run_phases(net, [[flow(order[i], order[(i + 1) % P]) for i in range(P)]])
    return 2 * (P - 1) * one


def overlapped(compute, comm, overlap):
    """Step time when a fraction `overlap` of the shorter of the two runs during the other.

    0 adds them; 1 takes the larger."""
    if not 0 <= overlap <= 1:
        raise ValueError("overlap is a fraction between 0 and 1")
    return compute + comm - overlap * min(compute, comm)


def bubble_fraction(stages, microbatches):
    """The share of a pipeline's time that a stage sits idle: (K - 1) / (M + K - 1), as in GPipe's schedule."""
    return (stages - 1) / (microbatches + stages - 1)


def pipeline_time(stage_time, stages, microbatches):
    """A pipeline of equal stages: M + K - 1 stage times, forward and backward of one microbatch per stage time."""
    return (microbatches + stages - 1) * stage_time


def megatron_flops(B, s, layers, h, V):
    """Narayanan et al. 2021, eq. (3): FLOPs of one iteration of a GPT with activation recomputation, GEMMs only.
    B sequences of s tokens, `layers` layers (their l), hidden size h, vocabulary V."""
    return 96 * B * s * layers * h**2 * (1 + s / (6 * h) + V / (16 * layers * h))


def megatron_params(layers, h, V, s):
    """Narayanan et al. 2021, eq. (2): parameters of their GPT configurations."""
    return 12 * layers * h**2 * (1 + 13 / (12 * h) + (V + s) / (12 * layers * h))


def training_seconds(tokens, params, gpus, per_gpu_flops):
    """Narayanan et al. 2021: end-to-end training time about 8 T P / (n X), recomputation included."""
    return 8 * tokens * params / (gpus * per_gpu_flops)


def sensitivity(f, base, spread=0.25):
    """f(**base) with each input alone moved to (1 - spread) and (1 + spread) times its value: {name: (low, high)}."""
    out = {}
    for name, value in base.items():
        out[name] = tuple(f(**{**base, name: value * k}) for k in (1 - spread, 1 + spread))
    return out
