"""Weekend problem: how much phase is worth to a reader of log-mel frames. The nearest-centroid
vowel rule of chapter 8 (25 ms, 40 bands, centroids from 60 original utterances of the training
speakers) labels the vowel frames of 30 new utterances rebuilt from their magnitudes: with the
true phase, with random phase, after Griffin-Lim (plain and fast), and from log-mel alone."""
import numpy as np
from lab import audio, speech

TRAIN = speech.corpus(60, seed=1)
TEST = speech.corpus(30, seed=2)
CHECKS = (1, 2, 5, 10, 25, 50, 100, 200)
MEL_PINV = np.linalg.pinv(audio.mel_filterbank())


def vowel_frames(wave, alignment):
    feats = audio.log_mel(wave)
    xs, ys = [], []
    for p, s, e in alignment:
        if p in speech.VOWELS:
            for k in range(round(s * 100) + 1, round(e * 100)):
                xs.append(feats[:, k] - feats[:, k].mean())
                ys.append(speech.VOWELS.index(p))
    return xs, ys


x, y = [], []
for u in TRAIN:
    xs, ys = vowel_frames(u.wave, u.alignment)
    x, y = x + xs, y + ys
x, y = np.array(x), np.array(y)
centroids = np.stack([x[y == v].mean(axis=0) for v in range(5)])


def snapshots(mag, length, momentum):
    phase = np.exp(2j * np.pi * np.random.default_rng(0).random(mag.shape))
    previous, out = np.zeros_like(phase), {}
    for i in range(1, CHECKS[-1] + 1):
        rebuilt = audio.stft(audio.istft(mag * phase, length=length))
        accelerated = rebuilt + momentum * (rebuilt - previous)
        previous, phase = rebuilt, np.exp(1j * np.angle(accelerated))
        if i in CHECKS:
            out[i] = audio.istft(mag * phase, length=length)
    return out


rows = {}  # name -> (frames right, frames, sum of SC)
for u in TEST:
    wave = u.wave.astype(np.float64)
    spec = audio.stft(wave)
    mag = np.abs(spec)
    rand = np.exp(2j * np.pi * np.random.default_rng(1).random(mag.shape))
    from_mel = np.maximum(MEL_PINV @ np.exp(audio.log_mel(wave)), 0)
    signals = {"true phase": wave, "random phase": audio.istft(mag * rand, length=len(wave))}
    for momentum, label in ((0.0, "plain"), (0.99, "fast")):
        for i, s in snapshots(mag, len(wave), momentum).items():
            signals[f"{label} {i:3d}"] = s
    signals["log-mel, plain 100"] = audio.griffin_lim(from_mel, 100, seed=0, length=len(wave))
    for name, s in signals.items():
        xs, ys = vowel_frames(s, u.alignment)
        guess = np.argmin(((np.array(xs)[:, None] - centroids[None]) ** 2).sum(axis=2), axis=1)
        sc = audio.spectral_convergence(mag, np.abs(audio.stft(s)))
        right, n, total = rows.get(name, (0, 0, 0.0))
        rows[name] = (right + int((guess == np.array(ys)).sum()), n + len(ys), total + sc)

print(f"{len(TEST)} test utterances, {rows['true phase'][1]} vowel frames")
print("signal                 mean spectral convergence   vowel accuracy")
for name, (right, n, total) in rows.items():
    print(f"{name:<22} {total / len(TEST):25.4f}   {100 * right / n:13.1f}%")
