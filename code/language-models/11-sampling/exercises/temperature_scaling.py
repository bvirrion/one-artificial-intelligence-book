"""Exercise 8: is the model calibrated? Validation loss on every window at several temperatures, and the entropy."""
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.trainer import windows

model, tok = base_model("small")
val, size = load_corpus("base").val, model.cfg.block_size
temperatures = [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
losses, entropy, count = torch.zeros(len(temperatures)), 0.0, 0
starts = torch.arange(0, len(val) - size - 1, size)
with torch.no_grad():
    for chunk in starts.split(256):
        x, y = windows(val, chunk, size)
        logits = model(x).flatten(0, 1)
        for i, t in enumerate(temperatures):
            losses[i] += F.cross_entropy(logits / t, y.flatten(), reduction="sum")
        logp = logits.log_softmax(dim=-1)
        entropy += -(logp.exp() * logp).sum().item()
        count += y.numel()
print(f"{count:,} validation tokens")
for t, loss in zip(temperatures, (losses / count).tolist(), strict=True):
    print(f"temperature {t:4.2f}  loss {loss:.4f}")
print(f"mean entropy at temperature 1: {entropy / count:.4f}")
