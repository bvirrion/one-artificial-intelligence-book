"""Guidance at scale 1 is the conditional model and at scale 0 the unconditional one."""
import _path  # noqa: F401
import torch
from lab.diffusion import guided
from s02_text_model import captions_to_context
from s04_train import trained
from s06_cfg import TEST

model, g = trained(), torch.Generator().manual_seed(0)
x, t = torch.randn(8, 3, 32, 32, generator=g), torch.full((8,), 0.5)
cond = captions_to_context(TEST[:8])
with torch.no_grad():
    c, u = model(x, t, cond), model(x, t, model.null_cond(8))
    for scale, want in ((1.0, c), (0.0, u)):
        gap = (guided(model, scale)(x, t, cond) - want).abs().max()
        print(f"scale {scale}: largest difference {gap:.2e}")
    print(f"conditional minus unconditional: mean size {(c - u).abs().mean():.4f},"
          f" against {c.abs().mean():.4f} for the prediction")
