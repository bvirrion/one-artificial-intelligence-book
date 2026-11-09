"""What a short prompt does to the two models of the chapter, and where the leaky model's gradient comes from."""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.trainer import sample, split, train

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    src = (STEPS / step).read_text(encoding="utf8").split("\ntok, tokens")[0]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)
    return module


tok, tokens = load_sample()
_, val = split(tokens)
starts = torch.randint(len(val) - 33, (256,), generator=torch.Generator().manual_seed(1234))
for name, step in (("masked", "s10_train.py"), ("unmasked", "s11_no_mask.py")):
    torch.manual_seed(1)
    model = load(step).TinyGPT(tok.vocab_size, d=64, block_size=32)
    train(model, tokens, quiet=True)
    losses = []
    with torch.no_grad():
        for length in (2, 5, 10, 16, 32):
            x = torch.stack([val[s : s + length] for s in starts.tolist()])
            y = torch.stack([val[s + length] for s in starts.tolist()])
            losses.append(f"{length}: {F.cross_entropy(model(x)[:, -1], y).item():.2f}")
    print(name, "loss at the last position, by prefix length:", "  ".join(losses))
    if name == "unmasked":
        for prompt in ("The ", "The", "The light"):
            print(repr(prompt), "->", repr(sample(model, tok, prompt, n=20)))
        x = torch.stack([val[s : s + 32] for s in starts.tolist()[:64]])
        y = torch.stack([val[s + 1 : s + 33] for s in starts.tolist()[:64]])
        logits = model(x)
        parameters = list(model.parameters())
        last = torch.autograd.grad(F.cross_entropy(logits[:, -1], y[:, -1]) / 32, parameters, retain_graph=True)
        others = F.cross_entropy(logits[:, :-1].flatten(0, 1), y[:, :-1].flatten())
        inner = torch.autograd.grad(others * 31 / 32, parameters)
        norm = lambda grads: torch.cat([g.flatten() for g in grads]).norm().item()  # noqa: E731
        print(f"gradient norm: last position {norm(last):.3f}, the other 31 positions {norm(inner):.3f}")
