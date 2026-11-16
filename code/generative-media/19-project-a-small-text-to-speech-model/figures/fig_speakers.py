"""Chart data: for each of the five training speakers, on 10 held-out sentences each, the
WER of the originals, of the model's frames read directly, and of the frames through the
vocoder."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import asr, speech  # noqa: E402
from s03_model import SPEAKERS  # noqa: E402
from s04_run import load  # noqa: E402
from s05_join import hear, read, speak  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model = load()[0]
with open(OUT / "speakers.csv", "w", encoding="utf8") as f:
    f.write("speaker,k,wer_original,wer_frames,wer_vocoder\n")
    for k, name in enumerate(SPEAKERS):
        us = [speech.utterance(s, name, (4, 4)) for s in range(19_700, 19_710)]
        texts = [u.text for u in us]
        row = [asr.wer(texts, [read(u.wave) for u in us]),
               asr.wer(texts, [hear(model, t, name) for t in texts]),
               asr.wer(texts, [read(speak(model, t, name)) for t in texts])]
        f.write(f"{name},{k}," + ",".join(f"{100 * w:.1f}" for w in row) + "\n")
        print(name, [round(100 * w, 1) for w in row])
