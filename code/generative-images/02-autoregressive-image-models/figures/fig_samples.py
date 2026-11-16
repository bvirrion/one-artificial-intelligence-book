"""Sixteen samples from each of three models: counted pixels, leaky mask, gated stacks."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_sequence import digits  # noqa: E402
from s02_count import fit_independent  # noqa: E402
from s04_network import PixelCNN  # noqa: E402
from s05_train import train  # noqa: E402
from s06_centre import sample  # noqa: E402
from s09_gated import GatedPixelCNN  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
tr, *_ = digits()
g = torch.Generator().manual_seed(0)
probs = fit_independent(tr)
indep = torch.multinomial(probs, 16, replacement=True, generator=g).T.reshape(16, 8, 8)
leaky = sample(train(PixelCNN(first="B"), tr), 16, g)[:, 0]
gated = sample(train(GatedPixelCNN(), tr), 16, g)[:, 0]


def tile(s):  # 16 images of 8x8 -> one 4x4 grid of 32x32, with a blank pixel between images
    canvas = torch.full((35, 35), -1)
    for k in range(16):
        r, c = divmod(k, 4)
        canvas[9 * r:9 * r + 8, 9 * c:9 * c + 8] = s[k]
    return canvas


grids = [tile(s) for s in (indep, leaky, gated)]
OUT.mkdir(parents=True, exist_ok=True)
rows = ["x,y,indep,leaky,gated"] + [f"{x},{y}," + ",".join(str(int(t[y, x])) for t in grids)
                                    for y in range(35) for x in range(35)]
(OUT / "samples.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
