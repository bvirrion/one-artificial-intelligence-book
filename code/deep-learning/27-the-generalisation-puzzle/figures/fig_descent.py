"""The second descent of random features: errors, norm and smallest singular value against
k, with and without ridge, and the bias-variance split, as two CSVs."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s08_features import sweep  # noqa: E402
from s13_bias_variance import decompose  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name

if __name__ == "__main__":
    rows = [f"{a['k']},{a['train']:.4f},{a['test']:.4f},{a['norm']:.4g},{a['smallest']:.4g},"
            f"{b['test']:.4f}" for a, b in zip(sweep(), sweep(ridge=0.1), strict=True)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "descent.csv").write_text("k,train,test,norm,smallest,ridge\n" + "\n".join(rows) + "\n",
                                     encoding="utf8")
    split = [f"{r['k']},{r['bias']:.4g},{r['variance']:.4g}" for r in decompose()]
    (OUT / "bv.csv").write_text("k,bias,variance\n" + "\n".join(split) + "\n", encoding="utf8")
