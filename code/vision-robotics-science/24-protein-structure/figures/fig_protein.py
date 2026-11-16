"""Figure data for chapter 24: four contact maps of test family 2000 from 300 sequences
(maps.png); precision at L/5 against depth (depth.csv); and the confidence head's
reliability at depths 1,000 and 30 (reliability.csv). Every model is cached by the steps."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import fold  # noqa: E402
import numpy as np  # noqa: E402
import protein  # noqa: E402
import structure  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
SCALE, GAP, L = 3, 12, 64
model, data = fold.trained(), fold.dataset("test")


def logits_of(k):
    with torch.no_grad():
        return model(torch.tensor(data["residue"][k])[None],
                     torch.tensor(data["pair"][k])[None])[0][0]


# maps.png: light grey the true contacts at least 6 apart, black the top L pairs of a score
k = int(np.nonzero((data["family"] == 2000) & (data["depth"] == 300))[0][0])
fam = protein.Family(2000)
gap = np.abs(np.arange(L)[:, None] - np.arange(L)[None])
far = gap >= protein.SEP
truth = fam.contact & far
mi = protein.mutual_information(fam.sample(1000, 0)[:300])
scores = [None, mi, protein.apc(mi), fold.contact_prob(logits_of(k)).numpy()]
sheet = np.ones((L * SCALE, 4 * L * SCALE + 3 * GAP))
for n, score in enumerate(scores):
    panel = np.ones((L, L))
    panel[truth] = 0.75 if score is not None else 0.0
    if score is not None:
        i, j = np.triu_indices(L, protein.SEP)
        best = np.argsort(-score[i, j], kind="stable")[:L]
        panel[i[best], j[best]] = panel[j[best], i[best]] = 0.0
    panel[gap < protein.SEP] = 0.92                         # the band left out, pale
    x = n * (L * SCALE + GAP)
    sheet[:, x:x + L * SCALE] = np.kron(panel, np.ones((SCALE, SCALE)))
    sheet[0, x:x + L * SCALE] = sheet[-1, x:x + L * SCALE] = 0.5     # a thin frame
    sheet[:, x] = sheet[:, x + L * SCALE - 1] = 0.5
Image.fromarray((sheet * 255).round().astype(np.uint8)).save(OUT / "maps.png")

rows, rel = [], {1000: [], 30: []}
head = structure.head()
for depth in (30, 100, 300, 1000):
    precisions = []
    for k in np.nonzero(data["depth"] == depth)[0]:
        contact = protein.Family(int(data["family"][k])).contact
        p = fold.contact_prob(logits_of(k)).numpy()
        precisions.append([protein.precision(data["pair"][k][..., 0], contact),
                           protein.precision(p, contact)])
        if depth in rel:
            out = structure.predict(model, data["residue"][k], data["pair"][k])
            with torch.no_grad():
                said = head(out["h"], out["spread"]).numpy()
            true = protein.Family(int(data["family"][k])).pos
            rel[depth].append(np.c_[said, 100 * protein.lddt(out["pos"], true)])
    rows.append([depth, *(f"{v:.3f}" for v in np.mean(precisions, 0))])
with open(OUT / "depth.csv", "w", newline="", encoding="utf8") as f:
    csv.writer(f).writerows([["depth", "apc", "model"], *rows])
with open(OUT / "reliability.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["depth", "bin", "said", "true", "residues"])
    for depth, parts in rel.items():
        both = np.concatenate(parts)
        for low in range(0, 100, 10):
            keep = (both[:, 0] >= low) & (both[:, 0] < low + 10)
            if keep.sum() >= 20:
                w.writerow([depth, low, f"{both[keep, 0].mean():.1f}",
                            f"{both[keep, 1].mean():.1f}", int(keep.sum())])
