"""Where the spikes sit: each letter the model emits takes one output frame or a few, the
blank the rest. Spike times of each word's first and last letters against the true times."""
import numpy as np
from lab import asr, speech


def frame_time(j, stride=4):
    """Centre, in seconds, of output frame j: the middle of the input frames it reads."""
    return (stride * j + (stride - 1) / 2) * asr.FRAME_S


def spikes(logp):
    """(symbol, first frame, last frame) of each run of a non-blank best-path symbol."""
    path, runs = np.asarray(logp.argmax(-1)), []
    for j, k in enumerate(path):
        if k != asr.BLANK and (j == 0 or path[j - 1] != k):
            runs.append([int(k), j, j])
        elif k != asr.BLANK:
            runs[-1][2] = j
    return runs


if __name__ == "__main__":
    model, _ = asr.asr("ctc")
    test = speech.corpus(200, seed=1, split="test")
    widths, starts, ends, inside, n = [], [], [], 0, 0
    for u, lp in zip(test, asr.logits(model, [u.wave for u in test]), strict=True):
        runs = spikes(lp)
        widths += [b - a + 1 for _, a, b in runs]
        letters = [r for r in runs if asr.VOCAB[r[0]] != " "]
        words = [w for w, _, _ in u.words]
        if asr.decode([r[0] for r in runs]).split() != words:
            continue  # only utterances read right, so letters match words
        i = 0
        for word, start, end in u.words:
            first, last = letters[i], letters[i + len(word) - 1]
            starts.append(frame_time(first[1]) - start)
            ends.append(frame_time(last[2]) - end)
            times = [frame_time(r[1]) for r in letters[i:i + len(word)]]
            inside += sum(start <= t <= end for t in times)
            n, i = n + len(word), i + len(word)
    widths = np.array(widths)
    print(f"{len(widths):,} spikes: {100 * np.mean(widths == 1):.1f}% one frame (40 ms) wide,"
          f" {100 * np.mean(widths == 2):.1f}% two")
    print(f"{len(starts):,} words read right: first letter {1000 * np.median(starts):+.0f} ms"
          f" from the word's start (median), last letter {1000 * np.median(ends):+.0f} ms"
          f" from its end")
    print(f"spikes inside their own word: {100 * inside / n:.1f}% of {n:,} letters")
