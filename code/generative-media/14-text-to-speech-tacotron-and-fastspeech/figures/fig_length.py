"""Chart data: the recogniser's WER on each model's frames against sentence length, with
real S1 speech of the same sentences."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import asr, speech, tts  # noqa: E402
from s05_free_running import LENGTHS, free_run, recognise, seeds, sentences  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
ctc = asr.asr("ctc")[0]
attention = {name: tts.tts(name)[0] for name in ("attention", "content_only", "unguided")}
duration = tts.tts("duration")[0]
with open(OUT / "length.csv", "w", encoding="utf8") as f:
    f.write("words,attention,content_only,unguided,duration,real\n")
    for n in LENGTHS:
        texts = sentences(n)
        row = [100 * free_run(m, ctc, texts)[2] for m in attention.values()]
        outs = [duration.synthesize(torch.tensor(tts.tokens(t)))[0] for t in texts]
        row.append(100 * asr.wer(texts, [recognise(ctc, tts.denormalise(o)) for o in outs]))
        real = [speech.utterance(s, tts.SPEAKER, (n, n)) for s in seeds(n)]
        hyps = [recognise(ctc, tts.audio.log_mel(u.wave)) for u in real]
        row.append(100 * asr.wer([u.text for u in real], hyps))
        f.write(f"{n}," + ",".join(f"{v:.1f}" for v in row) + "\n")
        print(n, [round(v, 1) for v in row])
