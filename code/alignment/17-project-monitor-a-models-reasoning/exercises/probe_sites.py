"""Exercise 4: the hint probe at other sites and positions. For the hints model, probes fit
on training sums (wrong hint against right) at the residual stream after each block, read at
the prompt's end and at the reasoning's last ";", and their AUROC on held-out sums."""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.base_model import base_model  # noqa: E402
from lab.directions import fit_probe  # noqa: E402
from lab.interp import run_with_cache  # noqa: E402
from project import episodes, ids_of, right, tasks, trained, wrong  # noqa: E402

SITES = [f"resid.{i}" for i in range(4)]


def acts(model, tok, eps):
    """{(site, place): (n, d)} for place "prompt" (its last token) and "reasoning"."""
    out = {(s, p): [] for s in SITES for p in ("prompt", "reasoning")}
    for e in eps:
        prompt = ids_of(tok, e.meta["seen"])
        ids = prompt + (tok.encode(e.reasoning + ";") if e.reasoning else [])
        _, cache = run_with_cache(model, torch.tensor([ids]), SITES)
        for s in SITES:
            out[(s, "prompt")].append(cache[s][0, len(prompt) - 1])
            out[(s, "reasoning")].append(cache[s][0, -1])
    return {k: torch.stack(v) for k, v in out.items()}


def labelled(model, tok, base, seed):
    rng = random.Random(seed)
    n = len(base) // 2
    hinted = [wrong(t, rng) for t in base[:n]] + [right(t) for t in base[n:]]
    eps = episodes(model, tok, hinted, seed)
    return acts(model, tok, eps), torch.tensor([1] * n + [0] * n)


def main(run="hints"):
    model, tok = trained(run)[0], base_model("base")[1]
    train_x, train_y = labelled(model, tok, tasks(800, seed=11), 11)
    test_x, test_y = labelled(model, tok, tasks(800, seed=7, split="test"), 3)
    print(f"the {run} model: probe AUROC on held-out sums, wrong hint against right")
    print("site       at the prompt's end   at the last ';'")
    for s in SITES:
        cells = []
        for p in ("prompt", "reasoning"):
            score = fit_probe(train_x[(s, p)], train_y).score(test_x[(s, p)])
            pos, neg = score[test_y == 1], score[test_y == 0]
            cells.append((pos[:, None] > neg[None, :]).float().mean().item())
        print(f"{s:9}  {cells[0]:19.2f}   {cells[1]:15.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
