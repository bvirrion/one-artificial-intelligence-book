import torch
import torch.nn.functional as F
from lab.accounting import flops, parameters
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.timing import profile_table

torch.manual_seed(0)
model = GPT(SMALL)  # untrained: a step's time does not depend on the values of the weights
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
data = load_corpus("sample").train
x, y = batch(data, 64, 16, torch.Generator().manual_seed(0))  # T=64, B=16
CLASSES = {  # operator names without their "aten::" prefix
    "matrix products": {"mm", "addmm", "bmm"},
    "loss": {"_log_softmax", "_log_softmax_backward_data", "nll_loss_forward",
             "nll_loss_backward"},
    "attention softmax, mask, scale": {"_softmax", "_softmax_backward_data", "masked_fill_",
                                       "masked_fill", "div"},
    "GELU and elementwise": {"gelu", "gelu_backward", "add", "add_", "mul", "mul_", "sum"},
    "layer norms": {"native_layer_norm", "native_layer_norm_backward"},
    "embeddings": {"embedding_dense_backward", "index_select"},
    "copies and fills": {"copy_", "_to_copy", "clone", "fill_", "zero_", "empty", "empty_strided",
                         "empty_like", "zeros", "cat"},
}


def gradients():
    """Forward, loss and backward: the part of a step that depends on the batch."""
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()


def update():
    """Clip and AdamW: the part that depends only on the parameters."""
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def classify(name):
    op = name.removeprefix("aten::")
    return next((c for c, names in CLASSES.items() if op in names), "views, autograd, dispatch")


def class_flops(cfg, B, T):
    """Training FLOPs of a step by class, lab.accounting's rules; a backward is twice a forward."""
    d, ff, h, N, n_v = cfg.d, cfg.ff_mult * cfg.d, cfg.heads, cfg.layers, cfg.vocab_size
    fwd = {"matrix products": N * (8 * T * d * d + 4 * h * T * T * cfg.head_d + 4 * T * d * ff)
           + 2 * T * d * n_v,
           "attention softmax, mask, scale": N * 4 * h * T * T,
           "GELU and elementwise": N * (2 * T * ff + T * d + 2 * T * d) + T * d,
           "layer norms": (2 * N + 1) * 7 * T * d,
           "loss": 3 * T * n_v}  # our rule for the loss: a softmax's 3 per logit
    assert sum(fwd.values()) - fwd["loss"] == flops(cfg, T, 1)["total"]  # lab.accounting's total
    counts = {name: 3 * B * f for name, f in fwd.items()}  # forward once, backward twice
    counts["clip and AdamW"] = 16 * parameters(cfg)["total"]  # our rule: clip 3, AdamW 13 each
    return counts


STEPS = 10
shares = dict.fromkeys([*CLASSES, "views, autograd, dispatch"], 0.0)
for r in profile_table(gradients, steps=STEPS, warmup=5):
    shares[classify(r["name"])] += r["self_s"] / STEPS
rows = profile_table(update, steps=STEPS, warmup=5)
shares["clip and AdamW"] = sum(r["self_s"] for r in rows) / STEPS
work = class_flops(SMALL, 16, 64)
total, total_flops = sum(shares.values()), sum(work.values())
print(f"{'class':31s} {'share of time':>13s} {'GFLOP/s':>8s}")
for name, s in shares.items():
    rate = f"{work[name] / s / 1e9:8.2f}" if work.get(name) else f"{'-':>8s}"
    print(f"{name:31s} {s / total:13.1%} {rate}")
print(f"{'whole step':31s} {'':13s} {total_flops / total / 1e9:8.2f}")
rest = 1 - shares["matrix products"] / total
print(f"matrix products made free: at most {1 / rest:.2f} times faster")
