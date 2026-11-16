"""Figures of ch. 5: maps.png (test image 0 and its maps by five methods, for the trained
network and for the same network with all three weight layers re-initialised; each map is
|map| scaled to its own largest value), cascade.csv and deletion.csv (read from the outputs
of s09 and s08)."""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 4
SHOWN = ("gradient", "grad x input", "SmoothGrad", "integrated", "occlusion")


def tile(a, invert=False):
    a = np.abs(a)
    a = a / a.max() if a.max() > 0 else a
    a = 1 - a if invert else a
    big = np.kron(a, np.ones((SCALE, SCALE)))
    return Image.fromarray((big * 255).round().astype(np.uint8))


def panels(rows, gap=8):
    w, h = rows[0][0].size
    out = Image.new("L", (len(rows[0]) * (w + gap) - gap, len(rows) * (h + gap) - gap), 255)
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            out.paste(im, (j * (w + gap), i * (h + gap)))
    return out


def column(name):
    return name.replace("grad x input", "gradxinput").replace("-", "")


def tables():
    """One column per method, one row per number of layers or share deleted."""
    s09 = (HERE / "outputs/s09_cascade.txt").read_text(encoding="utf8").splitlines()
    cols = {}
    for line in s09[2:]:
        name, rest = line.split(":", 1)
        cols[column(name.strip())] = re.findall(r"(-?\d\.\d{3})(?: \(\d+ empty\))?", rest)
    rows = ["layers," + ",".join(cols)]
    rows += [f"{k}," + ",".join(v[k] for v in cols.values()) for k in range(4)]
    (OUT / "cascade.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    s08 = (HERE / "outputs/s08_deletion.txt").read_text(encoding="utf8").splitlines()
    shares = [int(s) / 100 for s in re.findall(r"(\d+)%", s08[1])]
    cols = {}
    for line in s08[2:]:
        name, rest = line.split(":", 1)
        cols[column(name.strip())] = rest.split()
    rows = ["share," + ",".join(cols)]
    rows += [f"{s}," + ",".join(v[k] for v in cols.values()) for k, s in enumerate(shares)]
    (OUT / "deletion.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    from explain import METHODS, data, randomised, trained
    OUT.mkdir(parents=True, exist_ok=True)
    tables()
    model = trained()
    _, _, vx, _ = data()
    x = vx[:1]
    c = model(x).argmax(1)
    rows = []
    for m in (model, randomised(model, 3)):
        rows.append([tile(x[0, 0].numpy(), invert=True)]
                    + [tile(METHODS[name](m, x, c)[0, 0].numpy(), invert=True) for name in SHOWN])
    panels(rows).save(OUT / "maps.png")
    print((OUT / "cascade.csv").read_text(encoding="utf8"))
