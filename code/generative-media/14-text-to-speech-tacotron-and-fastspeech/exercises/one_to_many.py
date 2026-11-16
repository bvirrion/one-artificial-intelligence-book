"""Exercise 5: one sentence spoken by S1 ten times, with the same timing and with timings that
vary as lab.speech's do; the variance over time of each rendering, of their frame-by-frame mean,
and of the duration model's output for the same text."""

import numpy as np
import torch
from lab import audio, speech, tts


def variance(logmel):
    return float(np.mean(np.var(logmel, axis=1)))


def detail(logmel):
    return float(np.mean(np.var(logmel[:, 1:-1] - 0.5 * (logmel[:, :-2] + logmel[:, 2:]), 1)))


if __name__ == "__main__":
    text, phonemes, question = speech.sentence(70, (4, 4))
    fixed = speech.default_durations(phonemes, tts.SPEAKER, 0)
    print(text)
    for label, timing in (("same timing", fixed), ("own timing", None)):
        mels = [
            audio.log_mel(
                speech.synthesize(
                    phonemes, tts.SPEAKER, s, durations=timing, question=question
                )[0]
            )
            for s in range(10)
        ]
        t = min(m.shape[1] for m in mels)
        mean = np.mean([m[:, :t] for m in mels], axis=0)
        print(
            f"{label:<12} one rendering {np.mean([variance(m) for m in mels]):5.2f}"
            f" (detail {np.mean([detail(m) for m in mels]):.3f}), mean of ten"
            f" {variance(mean):5.2f} (detail {detail(mean):.3f})"
        )
    model = tts.tts("duration")[0]
    with torch.no_grad():
        frames = model.synthesize(torch.tensor(tts.tokens(text)))[0]
    m = tts.denormalise(frames)
    print(f"duration model {variance(m):5.2f} (detail {detail(m):.3f})")
