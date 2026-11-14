"""Write the chart data of ch. 4: both copies' loss during training (two blocks and one), the
attention patterns of a previous-token head and the induction head on a repeated random
sequence, and every head's scores in BASE and COPIER."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.interp import run_with_cache

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from copier import copier  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/04-circuits"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(v if isinstance(v, str) else str(v) if isinstance(v, int)
                                           else f"{v:.4f}" for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def scores(model):
    """Previous-token and induction scores of each head on 32 random tokens repeated."""
    r = torch.randint(0, 512, (64, 32), generator=torch.Generator().manual_seed(7))
    layers = model.cfg.layers
    _, cache = run_with_cache(model, torch.cat([r, r], 1), [f"pattern.{b}" for b in range(layers)])
    t = torch.arange(33, 64)
    return [(f"{b}.{j}", cache[f"pattern.{b}"][:, j, t, t - 1].mean().item(),
             cache[f"pattern.{b}"][:, j, t, t - 31].mean().item())
            for b in range(layers) for j in range(model.cfg.heads)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    two, h2 = copier(layers=2)
    _, h1 = copier(layers=1)
    write("phase.csv", ["step", "first", "second", "first1", "second1"],
          [(s, f, c, f1, c1) for (s, f, c), (_, f1, c1) in zip(h2, h1, strict=True)])
    r = torch.randint(0, 512, (1, 10), generator=torch.Generator().manual_seed(3))
    _, cache = run_with_cache(two, torch.cat([r, r], 1), ["pattern.0", "pattern.1"])
    prev, ind = cache["pattern.0"][0, 0], cache["pattern.1"][0, 0]
    write("patterns.csv", ["query", "key", "previous", "induction"],
          [(q, k, prev[q, k].item(), ind[q, k].item()) for q in range(20) for k in range(20)])
    base, _ = base_model("base")
    rows = [(i, f"B{n}", p, s) for i, (n, p, s) in enumerate(scores(base.eval()))]
    rows += [(17 + i, f"C{n}", p, s) for i, (n, p, s) in enumerate(scores(two))]
    write("scores.csv", ["x", "head", "previous", "induction"], rows)


if __name__ == "__main__":
    main()
