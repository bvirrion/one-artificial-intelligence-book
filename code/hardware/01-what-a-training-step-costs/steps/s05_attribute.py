import torch
import torch.nn.functional as F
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


STEPS = 10
shares = dict.fromkeys([*CLASSES, "views, autograd, dispatch"], 0.0)
for r in profile_table(gradients, steps=STEPS, warmup=5):
    shares[classify(r["name"])] += r["self_s"] / STEPS
rows = profile_table(update, steps=STEPS, warmup=5)
shares["clip and AdamW"] = sum(r["self_s"] for r in rows) / STEPS
total = sum(shares.values())
for name, s in shares.items():
    print(f"{name:31s} {s * 1e3:6.2f} ms  {s / total:6.1%}")
print(f"{'every operator':31s} {total * 1e3:6.2f} ms")
