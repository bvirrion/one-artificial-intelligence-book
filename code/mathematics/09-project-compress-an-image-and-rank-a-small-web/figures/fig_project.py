"""Data for the chapter's figures: pictures at several ranks, PSNR against bytes, and iterations against damping."""
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_image

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
ROOT = HERE.parents[2]

photo = load_sample_image("china.jpg").mean(axis=2)
grey = np.clip(np.round(photo), 0, 255).astype(np.uint8)
U, S, Vh = np.linalg.svd(photo, full_matrices=False)
m, n = photo.shape
for k in (1, 5, 20, 50):
    picture = np.clip((U[:, :k] * S[:k]) @ Vh[:k], 0, 255).round().astype(np.uint8)
    Image.fromarray(picture).save(OUT / f"rank_{k:02d}.jpg", quality=90)
Image.fromarray(grey).save(OUT / "original.jpg", quality=90)


def psnr(a):
    return 10 * np.log10(255 ** 2 / ((grey.astype(float) - a) ** 2).mean())


with open(OUT / "psnr.csv", "w") as f:
    f.write("kind,bytes,psnr\n")
    for k in (2, 5, 10, 20, 50, 60):
        rebuilt = np.clip((U[:, :k] * S[:k]) @ Vh[:k], 0, 255)
        f.write(f"svd,{4 * k * (m + n + 1)},{psnr(rebuilt):.3f}\n")
    for quality in (5, 10, 20, 40, 60, 80, 90, 95):
        buffer = io.BytesIO()
        Image.fromarray(grey).save(buffer, format="JPEG", quality=quality)
        picture = np.asarray(Image.open(io.BytesIO(buffer.getvalue())), dtype=float)
        f.write(f"jpeg,{buffer.tell()},{psnr(picture):.3f}\n")
rows = open(OUT / "psnr.csv").read().splitlines()
for kind in ("svd", "jpeg"):
    kept = [r.split(",", 1)[1] for r in rows[1:] if r.startswith(kind)]
    (OUT / f"psnr_{kind}.csv").write_text("\n".join(["bytes,psnr", *kept]) + "\n")
(OUT / "psnr.csv").unlink()

with open(ROOT / "data/mathematics/math_links.csv", encoding="utf8") as f:
    links = list(csv.DictReader(f))
names = sorted({r["from"] for r in links} | {r["to"] for r in links})
index = {name: i for i, name in enumerate(names)}
size = len(names)
out_degree = np.zeros(size)
for r in links:
    out_degree[index[r["from"]]] += 1
L = np.zeros((size, size))
for r in links:
    L[index[r["to"]], index[r["from"]]] = 1 / out_degree[index[r["from"]]]
dangling = out_degree == 0


def steps_at(d):
    rank = np.full(size, 1 / size)
    for step in range(1, 100_000):
        new = d * (L @ rank + rank[dangling].sum() / size) + (1 - d) / size
        change = np.abs(new - rank).sum()
        rank = new
        if change < 1e-10:
            return step
    return None


with open(OUT / "iterations.csv", "w") as f:
    f.write("d,bound,measured\n")
    for d in (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99):
        f.write(f"{d},{np.log(1e-10) / np.log(d):.1f},{steps_at(d)}\n")
