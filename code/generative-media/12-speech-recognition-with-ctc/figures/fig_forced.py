"""Chart data: histogram of forced-alignment word-start errors in 20 ms bins, on the 200 new
utterances of s08."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import asr, speech  # noqa: E402
from s07_spikes import frame_time  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model, _ = asr.asr("ctc")
test = speech.corpus(200, seed=1, split="test")
errors = []
for u, lp in zip(test, asr.logits(model, [u.wave for u in test]), strict=True):
    letters = [s for s in asr.forced_align(lp, asr.encode(u.text)) if asr.VOCAB[s[0]] != " "]
    i = 0
    for word, start, _ in u.words:
        errors.append(1000 * (frame_time(letters[i][1]) - start))
        i += len(word)
edges = np.arange(-200, 201, 20)
counts, _ = np.histogram(np.clip(errors, -199, 199), edges)
with open(OUT / "forced.csv", "w", encoding="utf8") as f:
    f.write("ms,count\n")
    for e, c in zip(edges[:-1] + 10, counts, strict=True):
        f.write(f"{e},{c}\n")
