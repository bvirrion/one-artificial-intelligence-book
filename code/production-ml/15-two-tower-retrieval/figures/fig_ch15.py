"""Chart data for chapter 15: recall at 50 by popularity decile for the three losses, and
the corrected towers' recall against the number of candidates kept."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
SRC = (HERE / "steps" / "s05_logq.py").read_text(encoding="utf8")
ns: dict = {}
exec(compile(SRC[:SRC.index("models = {")], "s05_logq.py", "exec"), ns)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tops = {name: ns["top_k"](ns["scores"](ns["fit"](ns[loss])), 500)
            for name, loss in (("full", "full_softmax"), ("inbatch", "in_batch"), ("logq", "in_batch_logq"))}
    with (OUT / "deciles.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["decile", "full", "inbatch", "logq"])
        rows = {name: ns["by_decile"](top[:, :50])[1:] for name, top in tops.items()}
        for d in range(10):
            w.writerow([d + 1] + [f"{rows[n][d]:.4f}" for n in ("full", "inbatch", "logq")])
    with (OUT / "candidates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "logq", "inbatch"])
        for k in (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500):
            w.writerow([k] + [f"{ns['recall_at_k'](tops[n][:, :k], ns['held'], k).mean():.4f}"
                              for n in ("logq", "inbatch")])


if __name__ == "__main__":
    main()
