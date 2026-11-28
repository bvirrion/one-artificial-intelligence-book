"""SMALL trained 300 steps with every linear layer's weight and input cast to E4M3 on the way
in, each with one scale per tensor, as a float8 matrix unit would see them; the gradient passes
the cast unchanged. Against float32, and against the same casts with no scale."""
import common  # noqa: F401
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.gpt import GPT
from precision_runs import run

E4M3 = torch.float8_e4m3fn


def cast(t, scaled):
    s = 448 / t.detach().abs().max().clamp(min=1e-12) if scaled else 1.0
    q = (t.detach() * s).to(E4M3).float() / s
    return t + (q - t.detach())  # forward: the float8 value; backward: the identity


def float8_model(scaled):
    torch.manual_seed(0)
    model = GPT(SMALL)
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.forward = (lambda x, m=m: F.linear(cast(x, scaled), cast(m.weight, scaled), m.bias))
    return model


for label, model in (("float32", None), ("E4M3, scale per tensor", float8_model(True)),
                     ("E4M3, no scale", float8_model(False))):
    curve, _ = run("float32", model=model, every=100)
    print(f"{label:23s}: loss at steps 100, 200, 300: " + ", ".join(f"{v:.3f}" for _, v in curve))
