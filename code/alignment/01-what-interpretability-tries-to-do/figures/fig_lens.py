"""Write the chart data of ch. 1: the logit lens's loss per block for BASE and an untrained BASE, the direct
logit attribution of 'ter', and the loss added by zero, mean and resample ablation of each head."""
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.interp import direct_logit_attribution, logit_lens, run_with_cache, run_with_patch, site_mean
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/alignment/01-what-interpretability-tries-to-do"
NAMES = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]


def lens_rows(model, x, y):
    _, cache = run_with_cache(model, x, NAMES)
    rows = []
    for i, name in enumerate(NAMES):
        per = cross_entropy(logit_lens(model, cache[name]).flatten(0, 1), y.flatten(), reduction="none")
        loss = per.view(x.shape[0], -1).mean(1)
        half = 2 * loss.std() / x.shape[0] ** 0.5
        rows.append((i, loss.mean().item(), half.item()))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = base_model("base")
    val = load_corpus("base").val
    x, y = batch(val, 128, 256, torch.Generator().manual_seed(11))
    torch.manual_seed(0)
    untrained = GPT(model.cfg)
    base, rand = lens_rows(model, x, y), lens_rows(untrained, x, y)
    lines = [f"{i},{b:.4f},{bh:.4f},{r:.4f},{rh:.4f}" for (i, b, bh), (_, r, rh) in zip(base, rand, strict=True)]
    (OUT / "lens.csv").write_text("x,base,base_err,untrained,untrained_err\n" + "\n".join(lines) + "\n",
                                  encoding="utf8")

    ids = torch.tensor([tok.encode("The proof in the coming chap")])
    shares = direct_logit_attribution(model, ids, tok.encode("ter")[0], heads=False)
    parts = ["embed"] + [f"{p}.{b}" for b in range(4) for p in ("attn", "mlp")] + ["bias"]
    lines = [f"{i},{name},{shares[name]:.4f}" for i, name in enumerate(parts)]
    (OUT / "dla.csv").write_text("x,name,share\n" + "\n".join(lines) + "\n", encoding="utf8")

    g = torch.Generator().manual_seed(7)
    x, y = batch(val, 128, 64, g)
    other, _ = batch(val, 128, 64, g)
    heads = [f"head.{b}.{j}" for b in range(4) for j in range(4)]
    _, theirs = run_with_cache(model, other, heads)

    def loss(patch):
        return cross_entropy(run_with_patch(model, x, patch).flatten(0, 1), y.flatten()).item()

    clean = loss({})
    lines = []
    for i, h in enumerate(heads):
        mean = site_mean(model, val, h, windows=256, seed=3)
        added = [loss({h: torch.zeros_like}) - clean, loss({h: lambda t, m=mean: m.expand_as(t)}) - clean,
                 loss({h: lambda t, h=h: theirs[h]}) - clean]
        lines.append(f"{i},{h[5:]}," + ",".join(f"{a:.4f}" for a in added))
    (OUT / "ablations.csv").write_text("x,head,zero,mean,resample\n" + "\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
