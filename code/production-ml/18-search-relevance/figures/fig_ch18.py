"""Chart data for chapter 18: BM25's saturating term frequency for three values of k1
against tf-idf's 1 + log tf, and the MRR by kind of query of four retrievers, read from
the captured output of steps/s11_hybrid.py."""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
KINDS = ("model", "type", "misspelt", "paraphrase")
SHOWN = {"BM25, spelling fixed": "bm25", "dense": "dense", "score fusion": "fusion",
         "reciprocal rank fusion": "rrf"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "saturation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tf", "k05", "k12", "k30", "logtf"])
        for tf in range(13):  # a document of average length, so b plays no part
            sat = [tf * (k1 + 1) / (tf + k1) for k1 in (0.5, 1.2, 3.0)]
            log = 1 + math.log(tf) if tf else 0.0
            w.writerow([tf, *(f"{v:.4f}" for v in sat), f"{log:.4f}"])
    rows = {}
    for line in (HERE / "outputs" / "s11_hybrid.txt").read_text(encoding="utf8").splitlines():
        for name, key in SHOWN.items():
            if line.startswith(name):
                rows[key] = line[22:].split()[:4]  # the four kinds; then all and nDCG
    with (OUT / "mrr.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "kind", *SHOWN.values()])
        for i, kind in enumerate(KINDS):
            w.writerow([i, kind, *(rows[k][i] for k in SHOWN.values())])


if __name__ == "__main__":
    main()
