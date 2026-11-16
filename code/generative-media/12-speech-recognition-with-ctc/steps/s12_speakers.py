"""WER by speaker, the held-out S6 included, on 60 new sentences each, with a 95% interval
from 2,000 bootstrap resamples of the sentences."""
import numpy as np
from lab import asr, speech

model, _ = asr.asr("ctc")
rng = np.random.default_rng(0)
print("speaker   pitch    WER     95% interval     CER")
for s in speech.SPEAKERS:
    test = speech.corpus(60, seed=2, speakers=(s,), split="test")
    hyps = [asr.ctc_greedy(lp) for lp in asr.logits(model, [u.wave for u in test])]
    edits = np.array([asr.edit_distance(asr.normalize(u.text).split(), h.split())
                      for u, h in zip(test, hyps, strict=True)])
    words = np.array([len(asr.normalize(u.text).split()) for u in test])
    boot = [edits[i].sum() / words[i].sum() for i in rng.integers(0, 60, (2000, 60))]
    low, high = np.percentile(boot, [2.5, 97.5])
    note = "  held out" if s.name == speech.HELD_OUT_SPEAKER.name else ""
    print(f"{s.name:<8} {s.f0:4.0f} Hz  {100 * edits.sum() / words.sum():5.1f}%"
          f"   {100 * low:5.1f} to {100 * high:5.1f}%"
          f"   {100 * asr.cer([u.text for u in test], hyps):5.1f}%{note}")
