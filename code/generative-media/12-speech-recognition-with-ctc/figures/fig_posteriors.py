"""Chart data: the blank's probability and the likeliest letter's over time for one new
utterance, the letters at their spikes, and the true word boundaries."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import asr, speech  # noqa: E402
from s07_spikes import frame_time, spikes  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model, _ = asr.asr("ctc")
u = speech.corpus(200, seed=1, split="test")[1]
p = np.exp(asr.logits(model, [u.wave])[0].numpy())
with open(OUT / "posteriors.csv", "w", encoding="utf8") as f:
    f.write("time,blank,letter\n")
    for j, row in enumerate(p):
        f.write(f"{frame_time(j):.3f},{row[asr.BLANK]:.4f},{row[1:].max():.4f}\n")
with open(OUT / "spikes.csv", "w", encoding="utf8") as f:
    f.write("time,prob,label\n")
    for k, a, b in spikes(asr.logits(model, [u.wave])[0]):
        j = a + int(np.argmax(p[a:b + 1, k]))
        label = "{\\textvisiblespace}" if asr.VOCAB[k] == " " else asr.VOCAB[k]
        f.write(f"{frame_time(j):.3f},{p[j, k]:.4f},{label}\n")
with open(OUT / "words.csv", "w", encoding="utf8") as f:
    f.write("word,start,end\n")
    for w, a, b in u.words:
        f.write(f"{w},{a:.3f},{b:.3f}\n")
print(u.text, f"{u.seconds:.2f} s, {len(p)} output frames")
