"""Timestamp tokens: a model trained with each word's start, rounded to 0.2 s, before the word.
Decoded with the time tokens allowed, its word starts against lab.speech's truth."""
import numpy as np
from lab import asr
from s04_greedy_ar import TEST

if __name__ == "__main__":
    model, _ = asr.seq2seq("s2s_times")
    errors, words, right = [], 0, 0
    for u in TEST[:100]:
        feats = asr.features(u.wave)
        tokens, _ = asr.greedy_decode(model, feats, suppress_times=False)
        times = [(t - asr.TIME0) * asr.TIME_STEP for t in tokens if t >= asr.TIME0]
        text = asr.tokens_text(tokens)
        words += len(u.words)
        if text.split() == [w for w, _, _ in u.words] and len(times) == len(u.words):
            right += 1
            errors += [t - start for t, (_, start, _) in zip(times, u.words, strict=True)]
    errors = np.array(errors)
    print(f"{right} of 100 sentences read right, one time per word: {len(errors)} word starts")
    print(f"error: median |error| {1000 * np.median(np.abs(errors)):.0f} ms, within 0.1 s"
          f" {100 * np.mean(np.abs(errors) <= 0.1):.1f}%, mean {1000 * errors.mean():+.0f} ms")
    starts = np.array([s for u in TEST[:100] for _, s, _ in u.words])
    floor = np.abs(np.round(starts / asr.TIME_STEP) * asr.TIME_STEP - starts)
    print(f"rounding to 0.2 s alone: median |error| {1000 * np.median(floor):.0f} ms")
