"""Chart data: the bottleneck sweep (s09) and the probe (s08) by width: similarity to the
target and to the source, the WER, and the probe's accuracy."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import vc  # noqa: E402
from lab import speech  # noqa: E402
from measure import centroid, scores  # noqa: E402
from s05_convert import rows  # noqa: E402
from s08_probe import codes  # noqa: E402
from s09_sweep import WIDTHS  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
enc = vc.speaker()[0]
s2, s5 = centroid(enc, "S2"), centroid(enc, "S5")
with open(OUT / "sweep.csv", "w", encoding="utf8") as f:
    f.write("width,to_target,to_source,wer,probe\n")
    for width in WIDTHS:
        model = vc.converter(width)[0]
        to5, to2, wer = scores(enc, rows(enc, model)[2][1], s5, s2)
        probe = LogisticRegression(max_iter=2000).fit(*codes(model, 90_000, 60))
        acc = probe.score(*codes(model, 95_000, 40))
        f.write(f"{width},{to5:.3f},{to2:.3f},{100 * wer:.1f},{100 * acc:.1f}\n")
        print(width, round(to5, 3), round(to2, 3), round(100 * wer, 1), round(100 * acc, 1))
print(len(speech.TRAIN_SPEAKERS), "speakers in the probe")
