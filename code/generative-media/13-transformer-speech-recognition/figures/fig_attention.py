"""Image and chart data: the last decoder layer's cross-attention over one test sentence (letters
down, encoder frames of 40 ms across), and each letter's forced-alignment frame from ch. 12's model."""
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import asr  # noqa: E402
from s04_greedy_ar import TEST  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
s2s, ctc = asr.seq2seq("s2s")[0], asr.asr("ctc")[0]
u = next(u for u in TEST if len(u.text) >= 22
         and asr.tokens_text(asr.greedy_decode(s2s, asr.features(u.wave))[0]) == asr.normalize(u.text))
tokens, weights = asr.greedy_decode(s2s, asr.features(u.wave))
w = weights[:len(tokens)].numpy()
w = w / w.max(axis=1, keepdims=True)
rgb = (colormaps["Blues"](w)[..., :3] * 255).astype(np.uint8)
Image.fromarray(rgb).resize((w.shape[1] * 8, w.shape[0] * 8), Image.NEAREST).save(
    OUT / "attention.png", optimize=True)
lp = asr.logits(ctc, [u.wave])[0]
aligned = asr.forced_align(lp, asr.encode(u.text))
with open(OUT / "attention_forced.csv", "w", encoding="utf8") as f:
    f.write("y,first,peak,label\n")  # y counts up from the last letter, which the image puts at the bottom
    for row in reversed(range(len(aligned))):
        k, a, _ = aligned[row]
        label = "{\\textvisiblespace}" if asr.VOCAB[k] == " " else asr.VOCAB[k]
        f.write(f"{len(aligned) - 1 - row},{a},{int(w[row].argmax())},{label}\n")
print(u.text, w.shape, f"{u.seconds:.2f} s")
