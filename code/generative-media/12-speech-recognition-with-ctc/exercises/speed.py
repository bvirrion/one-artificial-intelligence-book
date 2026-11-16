"""Exercise 5: the same sentences read slower and faster (lab.speech's rate: durations are
divided by it), and the model's WER and output frames a symbol (it keeps one frame in 4)."""
from dataclasses import replace

import numpy as np
from lab import asr, speech

model, _ = asr.asr("ctc")
base = speech.corpus(100, seed=4, split="test")
print("rate     WER      CER    output frames a symbol")
for scale in (0.7, 1.0, 1.4, 1.8):
    waves = []
    for i, u in enumerate(base):
        voice = speech.BY_NAME[u.speaker]
        voice = replace(voice, rate=voice.rate * scale)
        waves.append(speech.synthesize(u.phonemes, voice, seed=i, question=u.text.endswith("?"))[0])
    refs = [u.text for u in base]
    hyps = [asr.ctc_greedy(lp) for lp in asr.logits(model, waves)]
    per = np.mean([((len(w) // 160) // 4 + 1) / len(asr.encode(r))
                   for w, r in zip(waves, refs, strict=True)])
    print(f"x{scale:<4}  {100 * asr.wer(refs, hyps):5.1f}%  {100 * asr.cer(refs, hyps):5.1f}%"
          f"  {per:8.2f}")
