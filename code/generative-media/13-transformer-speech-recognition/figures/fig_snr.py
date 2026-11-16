"""Chart data: WER against SNR for the four recognisers of s07 (clean plotted at 50 dB)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s07_noise import SNRS, table  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = table()
names = {"CTC (chapter 12)": "ctc", "s2s": "s2s", "s2s_specaug": "specaug", "s2s_noise": "noise"}
with open(OUT / "snr.csv", "w", encoding="utf8") as f:
    f.write("snr," + ",".join(names.values()) + "\n")
    for i, snr in enumerate(SNRS):
        f.write(f"{50 if snr is None else snr}," + ",".join(f"{100 * rows[k][i]:.1f}" for k in names) + "\n")
