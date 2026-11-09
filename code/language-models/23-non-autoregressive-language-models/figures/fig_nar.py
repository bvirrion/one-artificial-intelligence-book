"""Chart data for chapter 23: the mask states of one continuation through 8 passes of
mask-predict (recomputed from the cached decoder), and the base model's loss, the distinct
bigrams and the laptop seconds of each way of writing (s07 and s08's captured outputs).
Seconds, once cached."""
import csv
import re
import sys
from pathlib import Path

import torch
from lab.corpus import batch, load_corpus

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


@torch.no_grad()
def states(model, prompt, passes, still_masked, mask, n):
    """mask_predict's loop for one prompt, argmax, recording after each pass which positions
    are masks (2), were written in this pass and kept (1), or were kept from before (0)."""
    ids = torch.cat([prompt, torch.full((1, n), mask)], 1)
    sure = torch.zeros(1, n)
    out = []
    for k in range(1, passes + 1):
        masked = ids[:, -n:] == mask
        probs = model(ids)[:, -n:].softmax(-1)
        probs[..., mask] = 0
        pick = probs.argmax(-1)
        p = probs.gather(-1, pick[..., None])[..., 0]
        ids[:, -n:] = torch.where(masked, pick, ids[:, -n:])
        sure = torch.where(masked, p, sure)
        keep = still_masked(k, passes)
        if keep:
            low = sure.topk(keep, dim=1, largest=False).indices
            ids[:, -n:] = ids[:, -n:].scatter(1, low, mask)
            sure = sure.scatter(1, low, 0.0)
        now = ids[0, -n:] == mask
        out.append([2 if now[i] else 1 if masked[0, i] else 0 for i in range(n)])
    return out


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from harness import nar_model
    from nar import MASK, PROMPT, N, still_masked

    OUT.mkdir(parents=True, exist_ok=True)
    prompts, _ = batch(load_corpus().val, PROMPT, 64, torch.Generator().manual_seed(3))
    grid = states(nar_model(), prompts[:1], 8, still_masked, MASK, N)
    with open(OUT / "refine.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pos", "pass", "state"])
        for k, row in enumerate(grid, 1):
            for i, s in enumerate(row):
                w.writerow([i, k, s])
    rows = {}
    for line in lines("s08_table"):
        m = re.match(r"\s+(\d+) pass(?:es)?\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", line)
        if m:
            rows[int(m.group(1))] = m.group(2, 3, 4)
        m = re.match(r"\s+base model\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", line)
        if m:
            base = m.group(1, 2, 3)
    for line in lines("s07_score_trap"):
        m = re.match(r"\s+real text\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", line)
        if m:
            real = m.group(1), m.group(3)
    with open(OUT / "passes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["passes", "seconds", "loss", "distinct"])
        for k in sorted(rows):
            w.writerow([k, *rows[k]])
    with open(OUT / "reference.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "seconds", "loss", "distinct"])
        w.writerow(["base", *base])
        w.writerow(["real", "nan", *real])


if __name__ == "__main__":
    main()
