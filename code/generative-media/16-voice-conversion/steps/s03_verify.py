"""Speaker verification on 40 voices the encoder never heard: a pair of utterances scores the
cosine of their embeddings, accepted above a threshold. The equal error rate, its threshold."""

import itertools

import numpy as np
import vc
from lab import speech
from measure import eer, embed


def trials(enc, n_voices=40, per=4, seed=3):
    """Cosine scores of every pair of utterances: same voice, and different voices."""
    e = []
    for i, v in enumerate(vc.voices(n_voices, seed)):
        us = [speech.utterance(seed * 10_000 + per * i + k, v) for k in range(per)]
        e.append([embed(enc, vc.mel(u)) for u in us])
    same = [float(a @ b) for es in e for a, b in itertools.combinations(es, 2)]
    flat = [(i, x) for i, es in enumerate(e) for x in es]
    different = [float(a @ b) for (i, a), (j, b) in itertools.combinations(flat, 2) if i != j]
    return same, different


if __name__ == "__main__":
    same, different = trials(vc.speaker()[0])
    rate, threshold = eer(same, different)
    print(f"{len(same)} same-voice pairs, {len(different):,} different-voice pairs")
    print(f"mean score: same voice {np.mean(same):.3f}, different {np.mean(different):.3f}")
    print(f"equal error rate {100 * rate:.1f}% at threshold {threshold:.3f}")
    same, different = np.array(same), np.array(different)
    for t in (threshold - 0.1, threshold + 0.1):
        print(
            f"threshold {t:.3f}: true pairs rejected {100 * np.mean(same < t):5.1f}%,"
            f" false pairs accepted {100 * np.mean(different >= t):5.1f}%"
        )
