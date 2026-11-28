"""Shared by chapter 1's exercises: a model of a given shape, its optimiser, a fixed batch and the step function."""
import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT

DATA = load_corpus("sample").train


def make_step(cfg, B, T, seed=0):
    """(model, step) for a fresh untrained model of shape cfg on one fixed batch of B windows of T tokens."""
    torch.manual_seed(seed)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = batch(DATA, T, B, torch.Generator().manual_seed(seed))

    def step():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss
    return model, step, x, y


CLASSES = {  # the classes of s05, operator names without their "aten::" prefix
    "matrix products": {"mm", "addmm", "bmm"},
    "loss": {"_log_softmax", "_log_softmax_backward_data", "nll_loss_forward", "nll_loss_backward"},
    "attention softmax, mask, scale": {"_softmax", "_softmax_backward_data", "masked_fill_", "masked_fill", "div"},
    "GELU and elementwise": {"gelu", "gelu_backward", "add", "add_", "mul", "mul_", "sum"},
    "layer norms": {"native_layer_norm", "native_layer_norm_backward"},
    "embeddings": {"embedding_dense_backward", "index_select"},
    "copies and fills": {"copy_", "_to_copy", "clone", "fill_", "zero_", "empty", "empty_strided", "empty_like",
                         "zeros", "cat"},
}
OTHER = "views, autograd, dispatch"


def classify(name):
    op = name.removeprefix("aten::")
    return next((c for c, names in CLASSES.items() if op in names), OTHER)


def class_flops(cfg, B, T):
    """s06's training FLOPs by class."""
    from lab.accounting import parameters
    d, ff, h, N, n_v = cfg.d, cfg.ff_mult * cfg.d, cfg.heads, cfg.layers, cfg.vocab_size
    fwd = {"matrix products": N * (8 * T * d * d + 4 * h * T * T * cfg.head_d + 4 * T * d * ff) + 2 * T * d * n_v,
           "attention softmax, mask, scale": N * 4 * h * T * T,
           "GELU and elementwise": N * (2 * T * ff + T * d + 2 * T * d) + T * d,
           "layer norms": (2 * N + 1) * 7 * T * d, "loss": 3 * T * n_v}
    counts = {name: 3 * B * f for name, f in fwd.items()}
    counts["clip and AdamW"] = 16 * parameters(cfg)["total"]
    return counts


def class_times(cfg, B, T, steps=10):
    """s05's attribution: seconds a step by class, and operator calls a step by class."""
    from lab.timing import profile_table
    model, _, x, y = make_step(cfg, B, T)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def gradients():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()

    def update():
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    times, calls = dict.fromkeys([*CLASSES, OTHER, "clip and AdamW"], 0.0), dict.fromkeys([*CLASSES, OTHER], 0)
    for r in profile_table(gradients, steps=steps, warmup=5):
        times[classify(r["name"])] += r["self_s"] / steps
        calls[classify(r["name"])] += r["calls"] // steps
    rows = profile_table(update, steps=steps, warmup=5)
    times["clip and AdamW"] = sum(r["self_s"] for r in rows) / steps
    calls["clip and AdamW"] = sum(r["calls"] for r in rows) // steps
    return times, calls
