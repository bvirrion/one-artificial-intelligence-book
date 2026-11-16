"""Ring-of-eight points, the codebook and its Voronoi cells, before and after k-means."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.toy2d import sample  # noqa: E402
from s01_quantise import lloyd  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
BOX = 3.0


def clip(poly, a, b):
    """Keep the part of a polygon where a . p <= b (one Sutherland-Hodgman pass)."""
    out = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        fp, fq = a @ p - b, a @ q - b
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            out.append(p + (q - p) * (fp / (fp - fq)))
    return out


def cells(codebook):
    """Each code's Voronoi cell inside the box, as a closed polygon."""
    result = []
    for k, c in enumerate(codebook):
        poly = [torch.tensor(v, dtype=torch.float64) for v in
                ((-BOX, -BOX), (BOX, -BOX), (BOX, BOX), (-BOX, BOX))]
        for j, d in enumerate(codebook):
            if j != k and poly:
                poly = clip(poly, 2 * (d - c), d @ d - c @ c)
        result.append(poly + poly[:1])
    return result


z = sample("ring8", 2000, torch.Generator().manual_seed(0)).float()  # as in s01
start = torch.randn(8, 2, generator=torch.Generator().manual_seed(1))
OUT.mkdir(parents=True, exist_ok=True)
rows = ["x,y"] + [f"{x:.4f},{y:.4f}" for x, y in z[:600].tolist()]
(OUT / "ring_points.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
for name, book in (("before", start), ("after", lloyd(z, start, 20))):
    rows = ["x,y"] + [f"{x:.4f},{y:.4f}" for x, y in book.tolist()]
    (OUT / f"codes_{name}.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    edges = ["x,y"]
    for poly in cells(book.double()):
        edges += [f"{p[0]:.4f},{p[1]:.4f}" for p in poly] + ["nan,nan"]
    (OUT / f"cells_{name}.csv").write_text("\n".join(edges) + "\n", encoding="utf8")
    print(name, [round(v, 2) for v in book.flatten().tolist()])
