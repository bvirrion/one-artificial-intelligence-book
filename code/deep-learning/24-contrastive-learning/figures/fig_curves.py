"""The main run's InfoNCE (mean of each 25 steps) and its probe every 100 steps, from the lab cache, as CSVs."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s04_train import trained  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name

if __name__ == "__main__":
    _, _, record = trained()
    losses = record["losses"]
    rows = [f"{end},{sum(losses[end - 25:end]) / 25:.3f}" for end in range(25, len(losses) + 1, 25)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "loss.csv").write_text("step,loss\n" + "\n".join(rows) + "\n", encoding="utf8")
    probes = [f"{step},{accuracy:.3f}" for step, accuracy in record["probes"]]
    (OUT / "probe.csv").write_text("step,probe\n" + "\n".join(probes) + "\n", encoding="utf8")
