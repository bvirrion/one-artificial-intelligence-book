"""Chart data: the share of marked texts still flagged, and their mean z-score, against the
share of tokens the substitution attack replaces (s05), at 200 tokens."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import mark  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
base, start, table = mark.model(), mark.prompts(), mark.green_table()
text = mark.texts("marked")[0][:, :200]
with open(OUT / "attack.csv", "w", encoding="utf8") as f:
    f.write("share,flagged,mean_z\n")
    for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        z = mark.z_score(mark.substitute(base, start, text, share), table)
        f.write(f"{share:.1f},{int((z > mark.THRESHOLD).sum())},{z.mean():.2f}\n")
