"""Exercise 4: listing s07's 8-bit inputs calibrated on text unlike the evaluation text: Python code, French, Hindi."""
from pathlib import Path

import torch
from lab.corpus import load_language, load_text

source = (Path(__file__).resolve().parents[1] / "steps" / "s07_bad_calibration.py").read_text(encoding="utf8")
exec(source[: source.index('print(f"float')])  # model, tok, val, layers, observe, quantise_input, full_loss
for name, text in [("Python code", load_text("code")), ("French", load_language("fr")), ("Hindi", load_language("hi"))]:
    data = torch.tensor(tok.encode(text)[: 32 * 128]).view(32, 128)  # noqa: F821
    ranges = observe(layers, data)  # noqa: F821
    hooks = [quantise_input(layer, *ranges[layer]) for layer in layers]  # noqa: F821
    low, high = ranges[model.head]  # noqa: F821
    print(f"{name:12s} head input {low:6.2f} to {high:5.2f}, loss {full_loss(model, val):.4f}")  # noqa: F821
    for hook in hooks:
        hook.remove()
