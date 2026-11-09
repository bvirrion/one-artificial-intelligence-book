"""Chart data for chapter 18, from the cached runs (no training here):
usage.csv, the effective number of experts in layer 2 over training: no balancing, router noise, balancing loss;
work.csv, validation loss against multiply-adds per token for each feed-forward kind;
domains.csv, layer 2's routing: each domain's share of an expert over that expert's overall share."""
import csv
import math
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name


def effective(shares):
    return 2 ** -sum(s * math.log2(s) for s in shares if s > 0)


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from lab.corpus import load_corpus
    from moe import MOE, run, trained

    OUT.mkdir(parents=True, exist_ok=True)
    runs = [run(1, **{**MOE, "aux_coef": 0.0}), run(1, **{**MOE, "aux_coef": 0.0, "noise": 1.0}), run(1, **MOE)]
    with open(OUT / "usage.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "none", "noise", "balanced"])
        for i, step in enumerate(runs[0]["steps"]):
            writer.writerow([step] + [f"{effective(r['load'][i][1]):.2f}" for r in runs])

    kinds = [("dense 256", {"ff_mult": 4}, 32_768, "north west"),
             ("dense 2048", {"ff_mult": 32}, 262_144, "east"),
             ("top-2", MOE, 33_792, "west"),
             ("top-1", {"experts": 16, "top_k": 1, "aux_coef": 0.01}, 33_792, "south west"),
             ("all 16", {"experts": 16, "top_k": 16, "aux_coef": 0.0, "hidden": 128}, 263_168, "east")]
    with open(OUT / "work.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "work", "val", "parameters", "anchor"])
        for label, spec, work, anchor in kinds:
            seeds = (1, 2, 3) if label in ("dense 256", "dense 2048", "top-2") else (1,)
            records = [run(s, **spec) for s in seeds]
            writer.writerow([label, work, f"{statistics.mean(r['val'] for r in records):.4f}",
                             records[0]["parameters"], anchor])

    corpus, model = load_corpus(), trained(1, **MOE)
    spans = [s for s in corpus.domains if s.split == "val"]
    names = sorted({s.domain for s in spans})
    n = (len(corpus.val) - 1) // 64 * 64
    domain = torch.zeros(n, dtype=torch.long)
    for s in spans:
        domain[s.start : min(s.end, n)] = names.index(s.domain)
    picks = []
    model.blocks[1].feed_forward.register_forward_pre_hook(
        lambda m, inp: picks.append(m.router(inp[0]).argmax(-1).flatten()))
    with torch.no_grad():
        for chunk in corpus.val[:n].view(-1, 64).split(64):
            model(chunk)
    e = torch.cat(picks)
    overall = torch.bincount(e, minlength=16) / len(e)
    with open(OUT / "domains.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["expert", "domain", "ratio"])
        for k in range(len(names)):
            share = torch.bincount(e[domain == k], minlength=16) / (domain == k).sum()
            for x in range(16):
                writer.writerow([x, k, f"{share[x] / overall[x]:.3f}"])
    print("domains:", ", ".join(names))


if __name__ == "__main__":
    main()
