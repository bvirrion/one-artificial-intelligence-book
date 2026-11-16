"""Chart data: the speaker embeddings of 12 utterances of each of the six speakers, projected
on their first two principal components."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import vc  # noqa: E402
from lab import speech  # noqa: E402
from measure import embed  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
enc = vc.speaker()[0]
rows = [(s.name, embed(enc, vc.mel(speech.utterance(60_000 + i, s))).numpy())
        for s in speech.SPEAKERS for i in range(12)]
x = np.stack([e for _, e in rows])
x = x - x.mean(0)
_, sv, vt = np.linalg.svd(x, full_matrices=False)
p = x @ vt[:2].T
with open(OUT / "embeddings.csv", "w", encoding="utf8") as f:
    f.write("speaker,pc1,pc2\n")
    for (name, _), (a, b) in zip(rows, p, strict=True):
        f.write(f"{name},{a:.4f},{b:.4f}\n")
print(f"variance on two components: {(sv[:2] ** 2).sum() / (sv ** 2).sum():.2f}")
