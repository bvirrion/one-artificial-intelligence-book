"""Weekend problem: the five vowels of lab.speech told apart by a nearest-centroid rule on single
log-mel frames, for several window lengths and numbers of mel bands. Centroids come from 60
utterances of the five training speakers; the test is 30 utterances of the same speakers and 30 of
the held-out speaker S6. Each frame is mean-removed over its bands (level does not count)."""
import numpy as np
from lab import audio, speech

TRAIN = speech.corpus(60, seed=1)
SAME = speech.corpus(30, seed=2)
HELD = speech.corpus(30, seed=3, speakers=(speech.HELD_OUT_SPEAKER,))


def frames(utterances, win, n_mels):
    n_fft = max(512, 2 ** int(np.ceil(np.log2(win))))
    xs, ys = [], []
    for u in utterances:
        feats = audio.log_mel(u.wave, n_mels=n_mels, n_fft=n_fft, win=win)
        for p, s, e in u.alignment:
            if p in speech.VOWELS:
                for k in range(round(s * 100) + 1, round(e * 100)):  # frames inside the vowel
                    xs.append(feats[:, k] - feats[:, k].mean())
                    ys.append(speech.VOWELS.index(p))
    return np.array(xs), np.array(ys)


def accuracy(win, n_mels, confusion=False):
    x, y = frames(TRAIN, win, n_mels)
    centroids = np.stack([x[y == v].mean(axis=0) for v in range(5)])
    scores, counts = [], []
    for test in (SAME, HELD):
        xt, yt = frames(test, win, n_mels)
        guess = np.argmin(((xt[:, None, :] - centroids[None]) ** 2).sum(axis=2), axis=1)
        scores.append((guess == yt).mean())
        counts.append(len(yt))
        if confusion and test is SAME:
            for v, name in enumerate(speech.VOWELS):
                wrong = np.bincount(guess[yt == v], minlength=5) / (yt == v).sum()
                others = wrong.copy()
                others[v] = -1
                other = int(others.argmax())
                print(f"  /{name}/: {100 * wrong[v]:5.1f}% right, most often taken for "
                      f"/{speech.VOWELS[other]}/ ({100 * wrong[other]:.1f}%)")
    return scores, [len(y)] + counts


print(" window   mel bands   frames: train, same, S6   same speakers   held-out S6")
for win, n_mels in ((80, 40), (160, 40), (400, 40), (800, 40), (1600, 40), (400, 10), (400, 20), (400, 80)):
    (same, held), n = accuracy(win, n_mels)
    print(f"{1000 * win / audio.SR:5.0f} ms   {n_mels:9d}   {n[0]:12d} {n[1]:5d} {n[2]:5d}"
          f"   {100 * same:12.1f}%   {100 * held:10.1f}%")
for name, test in (("same", SAME), ("S6", HELD)):
    _, y = frames(test, 400, 40)
    print(f"vowel frames in the {name} test:",
          ", ".join(f"/{v}/ {100 * (y == i).mean():.1f}%" for i, v in enumerate(speech.VOWELS)))
print("same speakers, 25 ms and 40 bands, vowel by vowel:")
accuracy(400, 40, confusion=True)
print("same speakers, 10 ms and 40 bands, vowel by vowel:")
accuracy(160, 40, confusion=True)
