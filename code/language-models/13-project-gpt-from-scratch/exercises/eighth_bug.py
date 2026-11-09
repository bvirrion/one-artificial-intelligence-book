"""Exercise 4: an evaluation whose targets are two tokens ahead, and a test that catches it."""
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus


@torch.no_grad()
def evaluate(model, data, T=128, n=64, shift=1):
    """Loss on n windows laid side by side; shift=2 is the bug."""
    x = torch.stack([data[i * T : i * T + T] for i in range(n)])
    y = torch.stack([data[i * T + shift : i * T + T + shift] for i in range(n)])
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


@torch.no_grad()
def training_loss(model, data, T=128, n=64):
    """The loss exactly as the training loop computes it, with lab.corpus's targets."""
    from lab.trainer import windows
    x, y = windows(data, torch.arange(n) * T, T)
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


model, _ = base_model("base")
val = load_corpus("base").val
reference = training_loss(model, val)
for shift in (1, 2):
    loss = evaluate(model, val, shift=shift)
    print(f"evaluation with targets {shift} ahead: {loss:.4f}; training loss on the same windows {reference:.4f}; "
          f"test {'passes' if abs(loss - reference) < 1e-6 else 'FAILS'}")
