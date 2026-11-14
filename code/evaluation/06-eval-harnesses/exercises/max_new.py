"""Exercise 6: B under the chat and the system format with a budget of 2 to 24 new tokens;
a reply that used the whole budget was cut."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Decoding, run  # noqa: E402
from variants import FORMATS, PARSERS, SUITE, model  # noqa: E402

b = model("B")
for fmt in ("chat", "system"):
    for n in (2, 4, 8, 12, 24):
        suite = SUITE.replace(format=FORMATS[fmt], decoding=Decoding(max_new=n),
                              grader=PARSERS["normalised"])
        res = run(suite, b)
        cut = sum(r["tokens"] == n for r in res.records)
        print(f"{fmt:<7} max_new {n:>2}  score {res.score()['all'].estimate:.3f}  cut {cut}")
