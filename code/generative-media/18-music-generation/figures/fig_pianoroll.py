"""Chart data: piano rolls of a training tune (tune 0) and of a tune the events model writes
(sample 0 of s04): one row per note, its pitch, start and length in eighths."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import gen  # noqa: E402
import lms  # noqa: E402
import music  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
made = music.notes_of(gen.sample_events(lms.lm("events")[0], 0))
with open(OUT / "pianoroll.csv", "w", encoding="utf8") as f:
    f.write("which,pitch,start,end\n")
    for which, notes in (("training", music.tune(0)[1]), ("generated", made)):
        for p, s, d in notes:
            f.write(f"{which},{p},{s},{s + d}\n")
