"""Figures of ch. 10: renders.png (held-out view 0 and one view from above: the truth,
chapter 9's NeRF with L = 6, and the grown and pruned splats), curves.csv (held-out PSNR and
splat count against step, without and with growth and pruning) and ratios.csv (histogram of
the fitted splats' axis ratios, longest over shortest, in bins of powers of 2)."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 5

if __name__ == "__main__":
    from lab.camera import ring
    from splats import fitted, nerf
    OUT.mkdir(parents=True, exist_ok=True)
    model = fitted(init="surface", n=500, densify=True, prune=True)
    field = nerf.trained(L=6)
    rows = []
    for cam in (nerf.cameras(held_out=True)[0], ring(5, 1.5, 4.0, (0, 0, 0.4), nerf.F, nerf.SIZE)[0]):
        with torch.no_grad():
            tiles = [nerf.views([cam])[0], nerf.render(field, cam), model.render(cam).numpy()]
        big = [np.kron(np.clip(a, 0, 1), np.ones((1, SCALE, SCALE))).transpose(1, 2, 0) for a in tiles]
        gap = np.ones((32 * SCALE, 6, 3))
        rows.append(np.concatenate([x for b in big for x in (b, gap)][:-1], 1))
    sheet = np.concatenate([rows[0], np.ones((6, rows[0].shape[1], 3)), rows[1]], 0)
    Image.fromarray((sheet * 255).round().astype(np.uint8)).save(OUT / "renders.png")
    plain = fitted(init="surface", n=500)
    lines = ["step,plain,grown,count"] + [f"{a[0]},{a[2]:.2f},{b[2]:.2f},{b[3]}"
                                         for a, b in zip(plain.history, model.history, strict=True)]
    (OUT / "curves.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    s = np.sort(model.scales().detach().numpy(), 1)
    ratio = s[:, 2] / s[:, 0]
    edges = 2.0 ** np.arange(0, 9)
    counts, _ = np.histogram(np.clip(ratio, 1, 255), edges)
    names = [f"{a:.0f}--{b:.0f}" for a, b in zip(edges[:-2], edges[1:-1], strict=True)] + ["128+"]
    lines = ["bin,low,high,count"] + [f"{n},{a:.0f},{b:.0f},{c}"
                                      for n, a, b, c in zip(names, edges[:-1], edges[1:], counts, strict=True)]
    (OUT / "ratios.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    print((OUT / "curves.csv").read_text(encoding="utf8"), (OUT / "ratios.csv").read_text(encoding="utf8"))
