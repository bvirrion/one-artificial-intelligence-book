"""Chart data: the cached runs' logs every 100 steps, on lab.speech and on LJ Speech: STFT loss,
adversarial and feature-matching terms, the discriminators' loss and the check spectral convergence."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s04_run import load  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
for data in ("speech", "ljspeech"):
    with open(OUT / f"run_{data}.csv", "w", encoding="utf8") as f:
        f.write("step,stft,adv,fm,d,sc\n")
        for step, recon, adv, fm, d, sc in load(data)[1]["log"]:
            f.write(f"{step},{recon:.4f},{adv:.4f},{fm:.4f},{d:.4f},{sc:.4f}\n")
