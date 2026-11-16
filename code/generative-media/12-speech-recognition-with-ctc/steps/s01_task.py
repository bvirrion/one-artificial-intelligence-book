"""The task: lab.speech utterances, their spellings, and 100 log-mel frames a second. How many
frames does each letter get, and how many after a front end that keeps one frame in s?"""
import numpy as np
from lab import asr, speech

utterances = speech.corpus(200, seed=0)
u = utterances[0]
print(f"text: {u.text!r} -> target {asr.normalize(u.text)!r}")
n = asr.features(u.wave).shape[1]
print(f"  {u.seconds:.2f} s, {n} frames, {len(asr.encode(u.text))} symbols")
print(f"  ids: {asr.encode(u.text)[:12]} ...")
print(f"vocabulary: {len(asr.VOCAB)} symbols, blank first: {''.join(asr.VOCAB)!r}")


def repeats(target):
    """Adjacent equal symbols: CTC must put a blank between them."""
    return sum(a == b for a, b in zip(target[:-1], target[1:], strict=True))


frames = np.array([asr.features(u.wave).shape[1] for u in utterances])
targets = [asr.encode(u.text) for u in utterances]
symbols = np.array([len(t) for t in targets])
need = symbols + np.array([repeats(t) for t in targets])
print(f"200 utterances: {frames.mean():.0f} frames, {symbols.mean():.1f} symbols on average")
for s in (1, 2, 4, 8):
    kept = (frames - 1) // s + 1
    print(f"keep 1 frame in {s}: {np.mean(kept / symbols):5.2f} frames a symbol,"
          f" fewest {np.min(kept / symbols):4.2f}; too short for CTC: {np.sum(kept < need)}")
