"""Figure data for chapter 28: hours to the first hit by method (quantiles of 100 runs); the
best true value measured so far against hours (mean of 30 runs); and how often two readers
continue a sentence exactly, for sentences they were trained on and held-out ones."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import numpy as np  # noqa: E402
import reread  # noqa: E402
import simlab  # noqa: E402
import torch  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_documents  # noqa: E402
from lab.sampling import generate  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


lab = simlab.Lab()
rows, curves = [], {}
for k, method in enumerate(("random", "gp", "forest")):
    hours = []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        order = simlab.random_search(lab, 1000, rng) if method == "random" else \
            simlab.closed_loop(lab, 1000, rng, method, stop_at_hit=True)[0]
        hours.append(simlab.hours_to_hit(lab, order))
    rows.append([k, method, *np.percentile(hours, [5, 25, 50, 75, 95]).round(1)])
    best = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        order = simlab.random_search(lab, 120, rng) if method == "random" else \
            simlab.closed_loop(lab, 120, rng, method)[0]
        best.append(np.maximum.accumulate(lab.truth[order]))
    curves[method] = np.mean(best, 0)
    print(method, rows[-1], flush=True)
write("hours.csv", ["k", "method", "p05", "p25", "median", "p75", "p95"], rows)
write("best.csv", ["hour", "random", "gp", "forest", "top"],
      [[h + 1, *(round(float(curves[m][h]), 4) for m in ("random", "gp", "forest")),
        round(float(lab.truth.max()), 4)] for h in range(120)])

model, tok = base_model("base")
model.eval()
lookup = reread.Lookup("\n".join(t for _, _, t in load_documents("base", split="train")))
rows = []
for k, split in enumerate(("train", "val")):
    sents = reread.sentences(split)
    found, base = 0, 0
    for s in sents:
        head, tail = s[:len(s) // 2], s[len(s) // 2:][:25]
        found += lookup.complete(head, 25) == tail
        ids = torch.tensor([tok.encode(head)])
        with torch.no_grad():
            out = generate(model, ids, 25, temperature=0.0)
        base += tok.decode(out[0, ids.shape[1]:].tolist())[:25] == tail
    rows.append([k, split, *(round(100 * n / len(sents), 1) for n in (found, base))])
    print(rows[-1], flush=True)
write("rediscovery.csv", ["k", "split", "lookup", "base"], rows)
