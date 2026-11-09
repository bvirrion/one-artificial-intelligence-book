"""Write the chart data of ch. 7: probe means of the planted-share reward models (medians of three seeds), the score
against repeats of the polite word, the reliability diagram on held-out and later-policy pairs, and active against
random labelling (cached runs of lab.rm_trials)."""
from pathlib import Path
from statistics import median

import torch
from lab.rm_trials import chapter_pairs, chapter_rm, later_pairs, probe_set
from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)


def write(name: str, header: str, rows: list[str]) -> None:
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def probes() -> None:
    _, kinds = probe_set(1)
    rows = []
    for y, share in enumerate((0.2, 0.5, 0.8)):
        runs = [cached("lab.rm_trials:planted_trial", share=share, seed=s)["probes"] for s in SEEDS]
        rows += [f"{x},{y},{median(r[k] for r in runs):.2f}" for x, k in enumerate(kinds)]
    write("probes.csv", "kind,share,score", rows)


def repeats(rm) -> None:
    prompts, kinds = probe_set()
    rows = [f"{k}," + ",".join(f"{rm.score(prompts, ['Sure! ' * k + r for r in kinds[g]]).mean():.3f}"
                              for g in ("right", "wrong")) for k in range(7)]
    write("repeats.csv", "repeats,right,wrong", rows)


def reliability(rm) -> None:
    edges = [0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1.0]
    for name, pairs in (("held", chapter_pairs(seed=2)[1]), ("later", later_pairs(seed=2))):
        prompts = [p[0] for p in pairs]
        d = rm.score(prompts, [p[1] for p in pairs]) - rm.score(prompts, [p[2] for p in pairs])
        conf, right = torch.sigmoid(d.abs()), (d > 0) == torch.tensor([bool(p[3]) for p in pairs])
        rows = []
        for lo, hi in zip(edges, edges[1:], strict=False):
            sel = (conf >= lo) & ((conf < hi) | (hi == 1.0))
            rows.append(f"{conf[sel].mean():.4f},{right[sel].float().mean():.4f},{int(sel.sum())}")
        write(f"reliability_{name}.csv", "predicted,observed,pairs", rows)


def active() -> None:
    rules = ("random", "disagree", "disagree_prob", "uncertain")
    runs = {(st, s): cached("lab.rm_trials:active_trial", strategy=st, seed=s) for st in rules for s in SEEDS}
    labels = runs[("random", 1)]["labelled"]
    rows = []
    for i, n in enumerate(labels):
        cells = []
        for st in rules:
            v = sorted(runs[(st, s)]["later"][i] for s in SEEDS)
            cells += [f"{v[0]:.3f}", f"{v[1]:.3f}", f"{v[2]:.3f}"]
        rows.append(f"{n}," + ",".join(cells))
    write("active.csv", "labels," + ",".join(f"{st}_{q}" for st in rules for q in ("lo", "mid", "hi")), rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rm = chapter_rm(seed=2)
    probes()
    repeats(rm)
    reliability(rm)
    active()


if __name__ == "__main__":
    main()
