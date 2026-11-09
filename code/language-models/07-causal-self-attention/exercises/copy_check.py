"""Weekend problem: after training without the mask, does the head simply copy the token it is shown?"""
import importlib.util
from pathlib import Path

import torch
from lab.data import load_sample
from lab.trainer import train

HERE = Path(__file__).resolve().parent.parent


def load(step: str):
    src = (HERE / "steps" / step).read_text(encoding="utf8").split("\ntok, tokens")[0]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)  # noqa: S102
    return module


def copy_fraction() -> float:
    tok, tokens = load_sample()
    torch.manual_seed(1)
    model = load("s11_no_mask.py").TinyGPT(tok.vocab_size, d=64, block_size=32)
    train(model, tokens, quiet=True)
    with torch.no_grad():
        ids = torch.arange(tok.vocab_size)
        x = model.token(ids) + model.position(torch.tensor(10))
        best = model.head(model.attention.value(x)).argmax(dim=-1)
        seen = torch.unique(tokens)
        return (best[seen] == seen).float().mean().item()


if __name__ == "__main__":
    print(f"the head copies its input for {copy_fraction():.3f} of the tokens that occur")
