"""Oversmoothing: how much each band moves over time in the frames each model writes, against
the real frames of the same sentences: the variance over time, which the alternation of speech
and silence dominates, and the fine detail, what is left after a three-frame smoothing."""

import numpy as np
import torch
from lab import audio, tts


def band_variance(logmel):
    """Variance over time of each of the 40 bands of a (40, T) log-mel, averaged over bands."""
    return float(np.mean(np.var(logmel, axis=1)))


def detail(logmel):
    """Variance over time of each band minus the mean of its two neighbouring frames: the
    frame-to-frame detail a smooth curve does not have, averaged over the bands."""
    high = logmel[:, 1:-1] - 0.5 * (logmel[:, :-2] + logmel[:, 2:])
    return float(np.mean(np.var(high, axis=1)))


if __name__ == "__main__":
    real = tts.corpus(30, seed=70, n_words=(4, 4))
    models = {name: tts.tts(name)[0] for name in ("attention", "duration", "variance")}
    mels = {"real speech": [audio.log_mel(u.wave) for u in real]}
    torch.manual_seed(0)
    for name, model in models.items():
        outs = [model.synthesize(torch.tensor(tts.tokens(u.text)))[0] for u in real]
        mels[name] = [tts.denormalise(f) for f in outs]
    base = [np.mean([f(m) for m in mels["real speech"]]) for f in (band_variance, detail)]
    print("frames        variance over time        fine detail")
    for name, ms in mels.items():
        v, d = (np.mean([f(m) for m in ms]) for f in (band_variance, detail))
        print(
            f"{name:<12} {v:7.2f} ({v / base[0]:.2f} of real)   {d:5.3f} ({d / base[1]:.2f})"
        )
