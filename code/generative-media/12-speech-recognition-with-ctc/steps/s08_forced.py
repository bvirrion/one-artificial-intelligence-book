"""Forced alignment: the Viterbi path through the CTC lattice of the known transcript, and each
word's start and end against lab.speech's truth."""
import numpy as np
from lab import asr, speech
from s07_spikes import frame_time

model, _ = asr.asr("ctc")
test = speech.corpus(200, seed=1, split="test")
starts, ends = [], []
for u, lp in zip(test, asr.logits(model, [u.wave for u in test]), strict=True):
    spans = asr.forced_align(lp, asr.encode(u.text))
    letters = [s for s in spans if asr.VOCAB[s[0]] != " "]
    i = 0
    for word, start, end in u.words:
        starts.append(frame_time(letters[i][1]) - start)
        ends.append(frame_time(letters[i + len(word) - 1][2]) - end)
        i += len(word)
for name, err in (("word start", np.array(starts)), ("word end", np.array(ends))):
    a = 1000 * np.abs(err)
    print(f"{name}: {len(err):,} boundaries, median error {np.median(a):.0f} ms,"
          f" 90th percentile {np.percentile(a, 90):.0f} ms,"
          f" mean signed {1000 * err.mean():+.0f} ms")
print(f"one output frame is {4 * 1000 * asr.FRAME_S:.0f} ms")
