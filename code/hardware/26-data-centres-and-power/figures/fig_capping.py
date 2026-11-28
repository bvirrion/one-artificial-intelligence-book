"""Writes figdata/hardware/26-data-centres-and-power/capping.csv and training.csv: time and energy
against the power cap, BERT inference on V100s, and the training average at 150 W. Published."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from published import CAP_INFER, CAP_TRAIN_150W  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/26-data-centres-and-power"
OUT.mkdir(parents=True, exist_ok=True)
lines = [f"{c},{t:.3f},{e:.3f}" for c, (t, e) in sorted(CAP_INFER.items())]
(OUT / "capping.csv").write_text("cap,time,energy\n" + "\n".join(lines) + "\n", encoding="utf8")
t, e = CAP_TRAIN_150W
(OUT / "training.csv").write_text(f"cap,time,energy\n150,{t:.3f},{e:.3f}\n", encoding="utf8")
print(f"{len(lines)} caps written")
