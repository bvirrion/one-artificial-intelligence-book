"""Write chart data: a 2-D projection of 40 science words, accuracy per relation, and the SGNS scores against PMI."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
from shared import RELATIONS, cooccurrences, index, pmi_cells, ppmi, scorecard, svd_space  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name
GROUPS = {
    "biology": "protein gene enzyme cell mitosis membrane chromosome bacteria",
    "chemistry": "acid sodium oxygen molecule ion hydrogen alcohol carbon",
    "earth": "river volcano rock sediment glacier mountain ocean plate",
    "finance": "price market option trade bond volatility futures stock",
    "maths": "theorem integral matrix vector proof function derivative series",
}


LABELLED = {"protein", "bacteria", "membrane", "sodium", "molecule", "alcohol", "river", "mountain", "plate",
            "bond", "volatility", "option", "theorem", "matrix", "vector"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    C = cooccurrences()
    X = svd_space(ppmi(C))
    chosen = [(g, w) for g, ws in GROUPS.items() for w in ws.split()]
    M = X[[index[w] for _, w in chosen]]
    M = M - M.mean(axis=0)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    xy = U[:, :2] * S[:2]
    for group in GROUPS:
        with open(OUT / f"pca_{group}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y", "word"])
            for (g, w), (x, y) in zip(chosen, xy, strict=True):
                if g == group:
                    writer.writerow([f"{x:.3f}", f"{y:.3f}", w if w in LABELLED else ""])
    with open(OUT / "accuracy.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["i", "relation", "excluded", "bare", "onlyb"])
        for i, relation in enumerate(RELATIONS):
            excl, bare, only_b = scorecard(X, relation)
            writer.writerow([i, relation, f"{excl:.3f}", f"{bare:.3f}", f"{only_b:.3f}"])


if __name__ == "__main__":
    main()
    assert pmi_cells
