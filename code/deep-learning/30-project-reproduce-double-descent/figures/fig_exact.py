"""The closed-form curve of random ReLU features on the digits, at n = 250 and n = 500:
training error, test error and test loss for every number of features k, as a CSV."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_exact import curve  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    small, large = curve(250), curve(500)
    rows = [f"{a[0]},{a[1]:.4f},{a[2]:.4f},{a[3]:.4f},{b[1]:.4f},{b[2]:.4f},{b[3]:.4f}"
            for a, b in zip(small, large, strict=True)]
    (OUT / "exact.csv").write_text("k,train250,error250,loss250,train500,error500,loss500\n"
                                   + "\n".join(rows) + "\n", encoding="utf8")
