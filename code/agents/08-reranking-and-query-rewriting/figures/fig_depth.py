"""Data for chapter 8's depth chart, measured: recall at k, k from 1 to 20, on the 190 test
questions, for BM25 alone, the linear reranker of s03 over BM25's top 50, and CROSS fused with
BM25 over the top 20 (s04)."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def main():
    sys.path.insert(0, str(HERE / "steps"))
    from lab.rag import first_hit

    with redirect_stdout(io.StringIO()):
        s03 = runpy.run_path(str(HERE / "steps" / "s03_learned.py"), run_name="figure")
        s04 = runpy.run_path(str(HERE / "steps" / "s04_cross.py"), run_name="figure")
    qs, chunks, first, test, X, model = (s03[k] for k in ("qs", "chunks", "first", "test", "X",
                                                          "model"))
    unseen = [j for j, t in enumerate(test) if t]
    ranks = {"bm25": [], "linear": [], "cross": []}
    for j in unseen:
        linear = [first[j][k] for k in np.argsort(-model.decision_function(X[j]), kind="stable")]
        for name, order in (("bm25", first[j]), ("linear", linear),
                            ("cross", s04["orders"](j)["fused"])):
            ranks[name].append(first_hit([chunks[i] for i in order], qs[j]))
    rows = ["k,bm25,linear,cross"]
    for k in range(1, 21):
        r = {n: np.mean([0 < x <= k for x in v]) for n, v in ranks.items()}
        rows.append(f"{k},{r['bm25']:.3f},{r['linear']:.3f},{r['cross']:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "depth.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
