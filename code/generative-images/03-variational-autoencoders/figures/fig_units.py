"""KL per latent unit on test digits: the collapsed PixelCNN-head VAE against free bits."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s10_collapse import DigitVAE, digits, train  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
tx, _, vx, _ = digits()
per_unit = {}
for name, kw in (("collapsed", {}), ("freebits", {"free_bits": 0.5})):
    model = train(DigitVAE(head="pixelcnn"), tx, **kw)
    with torch.no_grad():
        per_unit[name] = model.terms(vx, torch.Generator().manual_seed(0))[1]
OUT.mkdir(parents=True, exist_ok=True)
rows = ["unit,collapsed,freebits"] + [
    f"{i + 1},{per_unit['collapsed'][i]:.4f},{per_unit['freebits'][i]:.4f}" for i in range(8)]
(OUT / "units.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
