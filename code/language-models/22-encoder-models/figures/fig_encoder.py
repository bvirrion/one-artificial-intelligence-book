"""Chart data for chapter 22: s02's masked window token by token, fill accuracy against the mask rate (s06's
captured output), and retrieval recall by embedding (s10 to s12's captured outputs). Seconds, once cached."""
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


def tex(piece: str) -> str:
    """A token as TeX for a node in typewriter type, a space shown as a visible space."""
    out = "".join("\\" + c if c in "#$%&_{}" else c for c in piece)
    return out.replace(" ", "\\textvisiblespace{}") or "{}"


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from encoder import IGNORE, MASK, mask_tokens

    OUT.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    tok = corpus.tok
    g = torch.Generator().manual_seed(3)  # s02's draw
    x, _ = batch(corpus.val, 32, 1, g)
    inputs, labels = mask_tokens(x, 0.15, g)
    with open(OUT / "masked.csv", "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["pos", "text", "input", "target", "kind"])
        for i in range(14):
            t, a, b = x[0, i].item(), inputs[0, i].item(), labels[0, i].item()
            kind = "none" if b == IGNORE else "mask" if a == MASK else "same" if a == t else "random"
            w.writerow([i, tex(tok.decode([t])), "[M]" if a == MASK else tex(tok.decode([a])),
                        "{}" if b == IGNORE else tex(tok.decode([b])), kind])
    with open(OUT / "rate.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rate", "own", "at15", "loss250", "loss500"])
        for line in lines("s06_mask_rate"):
            if re.match(r"\s+0\.\d\d\s", line):
                w.writerow(line.split())
    found = {}
    for line in lines("s10_pool") + lines("s11_recall") + lines("s12_rerank"):
        m = re.match(r"\s+(.+?)\s+recall@1 ([\d.]+)(?:\s+(?:recall@10|in the top 20) ([\d.]+))?", line)
        if m:
            found[m.group(1)] = (m.group(2), m.group(3) or "nan")
    order = [("word vectors, weighted mean", "word vectors"), ("base model, mean of features", "base model"),
             ("first of the features", "encoder (first)"), ("mean of the features", "encoder (mean)"),
             ("reranked by the pair", "reranked")]
    with open(OUT / "recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "name", "at1", "at10"])
        for i, (key, name) in enumerate(order):
            w.writerow([i, name, *found[key]])


if __name__ == "__main__":
    main()
