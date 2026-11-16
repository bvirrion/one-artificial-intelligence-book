"""Exercise 5: the target known from 1, 3 or 10 utterances of S6: S2's sentences converted to
each centroid, and their similarity to S6's centroid from 10 utterances."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import vc  # noqa: E402
from measure import centroid, convert, scores, sources  # noqa: E402

if __name__ == "__main__":
    enc, model = vc.speaker()[0], vc.converter(4)[0]
    s2, full = centroid(enc, "S2"), centroid(enc, "S6", 10)
    src = sources("S2")
    print("utterances of S6   similarity to S6 (10)   to S2    WER")
    for n in (1, 3, 10):
        target = centroid(enc, "S6", n)
        to6, to2, wer = scores(enc, [convert(model, f, target) for f in src], full, s2)
        print(f"{n:17d}   {to6:21.3f}   {to2:5.3f}   {100 * wer:5.1f}%")
