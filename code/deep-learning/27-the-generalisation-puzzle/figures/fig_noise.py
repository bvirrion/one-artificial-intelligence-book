"""Training curves at true, half random and random labels, and the test error against the
fraction of labels redrawn, as two CSVs."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_fit import run  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name

if __name__ == "__main__":
    runs = {"true": run(), "half": run(noise=0.5), "random": run(noise=1.0)}
    longest = max(len(h) for h in runs.values())
    rows = []
    for e in range(longest):
        cells = []
        for h in runs.values():
            cells += [f"{h[e]['loss']:.5f}", f"{h[e]['train']:.4f}"] if e < len(h) else ["nan"] * 2
        rows.append(",".join([str(e + 1), *cells]))
    head = ",".join(["epoch"] + [f"{k}_{c}" for k in runs for c in ("loss", "train")])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "curves.csv").write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf8")
    noise = [(p, run(noise=p)[-1]) for p in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)]
    lines = [f"{p},{1 - last['train']:.4f},{1 - last['test']:.4f}" for p, last in noise]
    (OUT / "noise.csv").write_text("redrawn,train,test\n" + "\n".join(lines) + "\n", encoding="utf8")
