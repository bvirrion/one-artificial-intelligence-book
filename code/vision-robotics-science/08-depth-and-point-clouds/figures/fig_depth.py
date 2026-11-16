"""Figures of ch. 8: stereo.csv (s02's depth error against distance, measured and by the
rule), depth.png (a held-out room twice as large: the image, its true depth, the L1 model's
depth and the scale-invariant model's depth after rescaling, on one colour scale) and
pooling.csv (each pooling's accuracy on 500 test clouds as points are dropped at random)."""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 6


def stereo():
    text = (HERE / "outputs/s02_error.txt").read_text(encoding="utf8")
    rows = ["low,high,middle,measured,rule"]
    for lo, hi, err, rule in re.findall(r"([\d.]+)-([\d.]+) m .*?depth error ([\d.]+) m,"
                                        r" rule ([\d.]+) m", text):
        rows.append(f"{lo},{hi},{(float(lo) + float(hi)) / 2:.2f},{err},{rule}")
    (OUT / "stereo.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


def grey_scale(depth, top):
    """Near is dark, far is light: depth / top, clipped, enlarged."""
    a = np.clip(depth / top, 0, 1)
    return Image.fromarray((np.kron(a, np.ones((SCALE, SCALE))) * 255).round().astype(np.uint8))


def rgb(image):
    big = np.kron(image, np.ones((1, SCALE, SCALE)))
    return Image.fromarray((big.transpose(1, 2, 0) * 255).round().astype(np.uint8)).convert("L")


def panels(tiles, gap=8):
    w, h = tiles[0].size
    out = Image.new("L", (len(tiles) * (w + gap) - gap, h), 255)
    for j, im in enumerate(tiles):
        out.paste(im, (j * (w + gap), 0))
    return out


if __name__ == "__main__":
    import torch
    from depthnet import data, predict, trained
    from pointnets import accuracy
    from pointnets import trained as point_trained
    from shapes import clouds
    OUT.mkdir(parents=True, exist_ok=True)
    stereo()
    ims, truth = data(300, seed=2, scale=2.0)
    i = 0
    l1 = predict(trained(loss="l1"), ims[i:i + 1])[0]
    si = predict(trained(loss="si"), ims[i:i + 1])[0]
    si = si * np.exp(np.mean(np.log(truth[i]) - np.log(si)))
    top = truth[i].max()
    panels([rgb(ims[i]), grey_scale(truth[i], top), grey_scale(l1, top),
            grey_scale(si, top)]).save(OUT / "depth.png")
    print(f"room {i}: true depth {truth[i].min():.2f} to {top:.2f} m; L1 model"
          f" {l1.min():.2f} to {l1.max():.2f} m")
    x, y = clouds(500, seed=2)
    rng = np.random.default_rng(0)
    rows = ["points,max,mean,sum"]
    models = {p: point_trained(net="pointnet", pool=p) for p in ("max", "mean", "sum")}
    for k in (128, 96, 64, 32, 16, 8):
        sub = np.stack([c[rng.permutation(128)[:k]] for c in x])
        with torch.no_grad():
            accs = [accuracy(models[p], sub, y) for p in ("max", "mean", "sum")]
        rows.append(f"{k}," + ",".join(f"{a:.3f}" for a in accs))
    (OUT / "pooling.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    print((OUT / "pooling.csv").read_text(encoding="utf8"))
