"""Chart data: the audio mark's z-score on the marked clip as made and after each of the five
transformations (s06, s07)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from media import clip, detect_audio, mark_audio, transforms  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
marked = mark_audio(clip())
rows = [("as made", detect_audio(marked))]
rows += [(name, detect_audio(change(marked))) for name, change in transforms().items()]
with open(OUT / "audio.csv", "w", encoding="utf8") as f:
    f.write("transform,z\n")
    for name, z in rows:
        f.write(f"{name},{z:.2f}\n")
