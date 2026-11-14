"""Write the chart data of ch. 6: recovered true features against L0 on the toy model, for
L1 and TopK dictionaries (as s02 and s03); the loss recovered against L0 of the twelve TopK
and four L1 dictionaries on BASE (as exercises/frontier.py); the held-out activations of
feature 11 by rank, with its top and middle ten (as s08); and the firing frequencies of the
tied and the untied dictionaries (as s09)."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import sae_report, train_sae

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from dictionary import SITE, activations, dictionary  # noqa: E402
from truth import recovery, toy_hidden  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/06-sparse-autoencoders"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, int) else f"{v:.4f}"
                                           for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def toy():
    h, _, W = toy_hidden()
    l1, topk = [], []
    for pen in (0.01, 0.03, 0.1, 0.3, 1.0):
        sae = train_sae(h, m=40, l1=pen, batch_size=1024)
        l1.append((sae_report(sae, h)["l0"], int((recovery(sae, W) > 0.9).sum())))
    for k in (1, 2, 4):
        sae = train_sae(h, m=40, k=k, batch_size=1024)
        topk.append((sae_report(sae, h)["l0"], int((recovery(sae, W) > 0.9).sum())))
    return l1, topk


def frontier(xv):
    model, _ = base_model("base")
    model.eval()
    val = load_corpus("base").val
    rows = []
    for m in (256, 1024, 4096):
        for k in (4, 8, 16, 32):
            r = sae_report(dictionary(m=m, k=k), xv, model, SITE, val)
            rows.append((m, k, r["l0"], r["loss_recovered"]))
    for l1 in (0.01, 0.03, 0.1, 0.3):
        r = sae_report(dictionary(m=1024, k=None, l1=l1), xv, model, SITE, val)
        rows.append((0, l1, r["l0"], r["loss_recovered"]))
    return rows


@torch.no_grad()
def bands(j=11):
    """Feature j's nonzero held-out values by rank, on the windows lab.sae.feature_contexts
    reads by default; and the ranks of its top ten and its middle ten, as that function picks
    them."""
    xb, _ = activations("val", windows=256, seed=1)
    f = dictionary(m=1024, k=16).encode(xb)[:, j]
    on = f[f > 0].sort(descending=True).values.tolist()
    lo = len(on) // 2 - 5
    rows = [(r + 1, v) for r, v in enumerate(on)]
    return rows, rows[:10], rows[lo : lo + 10]


@torch.no_grad()
def frequencies(xv):
    """Features per bin of log10 firing frequency, -5 to 0 in steps of 0.25, tied and untied;
    dead features are counted in the first bin."""
    rows = []
    edges = torch.arange(-5.0, 0.01, 0.25)
    for tied in (True, False):
        freq = (dictionary(m=1024, k=16, tied=tied).encode(xv) > 0).float().mean(0)
        lg = freq.clamp(min=1e-5).log10()
        counts = [int(((lg >= a) & (lg < b)).sum()) for a, b in zip(edges[:-1], edges[1:],
                                                                     strict=True)]
        counts[0] += int((lg < edges[0]).sum())
        rows.append(counts)
    return [(i, (edges[i] + 0.125).item(), rows[0][i], rows[1][i])
            for i in range(len(edges) - 1)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    l1, topk = toy()
    write("toy_l1.csv", ["l0", "recovered"], l1)
    write("toy_topk.csv", ["l0", "recovered"], topk)
    xv, _ = activations("val", windows=256, seed=3)
    rows = frontier(xv)
    for m in (256, 1024, 4096):
        mine = [r for r in rows if r[0] == m]
        write(f"frontier_{m}.csv", ["m", "k", "l0", "recovered"], mine)
    l1 = [r[1:] for r in rows if r[0] == 0]
    write("frontier_l1.csv", ["penalty", "l0", "recovered"], l1)
    every, top, middle = bands()
    write("bands.csv", ["rank", "value"], every)
    write("bands_top.csv", ["rank", "value"], top)
    write("bands_middle.csv", ["rank", "value"], middle)
    write("frequencies.csv", ["bin", "log10freq", "tied", "untied"], frequencies(xv))


if __name__ == "__main__":
    main()
