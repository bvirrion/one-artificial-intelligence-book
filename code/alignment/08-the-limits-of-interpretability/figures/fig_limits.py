"""Write the chart data of ch. 8: the share of contexts that fit a feature's label in each
band (as s01), the share of chapter 6's features with a partner in the seed-2 dictionary
against the cosine threshold (as s05), and the nats lost when each block's stand-in replaces
it (as s07)."""
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from dicts import SITE, activations, dictionary  # noqa: E402
from earlier import base_transcoders  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.interp import collect  # noqa: E402
from lab.sae import sae_report  # noqa: E402
from lab.transcoder import transcoder_report  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/08-the-limits-of-interpretability"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, (int, str)) else f"{v:.4f}"
                                           for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def bands():
    model, _ = base_model("base")
    acts, ids = collect(model.eval(), load_corpus("base").val, SITE, 256, seed=1)
    tokens, codes = ids.flatten(), dictionary().encode(acts)
    g = torch.Generator().manual_seed(2)
    share, n = {"top": [], "middle": [], "low": [], "random": []}, 0
    for j in torch.randperm(1024, generator=g).tolist():
        f = codes[:, j]
        on = (f > 0).nonzero().flatten()
        if len(on) < 80:
            continue
        order = on[f[on].argsort(descending=True)]
        label = Counter(tokens[order[:20]].tolist()).most_common(1)[0][0]
        mid = len(order) // 2
        rows = {"top": order[:20], "middle": order[mid - 10 : mid + 10], "low": order[-20:],
                "random": order[torch.randperm(len(order), generator=g)[:20]]}
        for band, r in rows.items():
            share[band].append((tokens[r] == label).float().mean().item())
        n += 1
        if n == 50:
            break
    write("bands.csv", ["band", "fit", "half"],
          [(b, torch.tensor(s).mean().item(), int((torch.tensor(s) >= 0.5).sum()) / 50)
           for b, s in share.items()])


def seeds():
    one, two = dictionary(seed=1), dictionary(seed=2)
    cos = (F.normalize(one.W_dec, dim=1) @ F.normalize(two.W_dec, dim=1).T).detach()
    rows, cols = linear_sum_assignment(cos.numpy(), maximize=True)
    matched, nearest = cos[rows, cols], cos.max(1).values
    write("seeds.csv", ["threshold", "matched", "nearest"],
          [(t / 100, (matched > t / 100).float().mean().item(),
            (nearest > t / 100).float().mean().item()) for t in range(10, 100, 5)])


def remainder():
    model, _ = base_model("base")
    model.eval()
    val, tcs = load_corpus("base").val, base_transcoders()
    rows = []
    for b in range(4):
        r = transcoder_report(model, {b: tcs[b]}, val)
        rows.append((f"FF{b}", r["loss_replaced"] - r["loss_clean"], r["loss_recovered"]))
    r = transcoder_report(model, tcs, val)
    rows.append(("all", r["loss_replaced"] - r["loss_clean"], r["loss_recovered"]))
    x, _ = activations(split="val", windows=256, seed=3)
    s = sae_report(dictionary(), x, model, SITE, val)
    rows.append(("SAE", s["loss_spliced"] - s["loss_clean"], s["loss_recovered"]))
    write("remainder.csv", ["part", "nats", "recovered"], rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    bands()
    seeds()
    remainder()
