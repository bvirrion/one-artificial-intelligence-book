"""What every step measures: speaker embeddings and their centroids, conversion of whole
utterances, the recogniser's reading of converted frames, equal error rate."""

from functools import lru_cache

import numpy as np
import torch
import vc
from lab import asr, speech

TEXTS = [speech.sentence(70 * 1000 + i, (4, 4))[0] for i in range(30)]


def embed(enc, frames):
    """Unit speaker embedding (64,) of (T, 40) frames."""
    with torch.no_grad():
        return enc(frames[None])[0]


def centroid(enc, name, n=10, seed=50):
    """The mean embedding, renormalised, of n utterances of a speaker: who to convert to."""
    us = [speech.utterance(seed * 1000 + i, name) for i in range(n)]
    e = torch.stack([embed(enc, vc.mel(u)) for u in us])
    return torch.nn.functional.normalize(e.mean(0), dim=0)


def convert(model, frames, emb):
    """Whole-utterance conversion: frames padded to a multiple of 4, the result cut back."""
    t = frames.shape[0]
    x = torch.nn.functional.pad(frames, (0, 0, 0, -t % 4))[None]
    with torch.no_grad():
        return model(x, emb[None])[0, :t]


@lru_cache(maxsize=1)
def recogniser():
    return asr.asr("ctc")[0]


def read(frames) -> str:
    """Chapter 12's recogniser on normalised (T, 40) frames."""
    logmel = vc.to_logmel(frames)
    f = (logmel - logmel.mean(1, keepdims=True)) / (logmel.std(1, keepdims=True) + 1e-5)
    x = torch.tensor(f, dtype=torch.float32)[None]
    with torch.no_grad():
        lp, n = recogniser()(x, torch.tensor([f.shape[1]]))
    return asr.ctc_greedy(lp[0, : int(n[0])])


def sources(name, texts=TEXTS):
    """The sentences spoken by one speaker, as frames; the same seeds for every speaker."""
    return [vc.mel(speech.utterance(70 * 1000 + i, name, (4, 4))) for i in range(len(texts))]


def scores(enc, outputs, target, source):
    """Mean cosine of the outputs' embeddings to two centroids; the WER of their reading."""
    e = torch.stack([embed(enc, f) for f in outputs])
    wer = asr.wer(TEXTS[: len(outputs)], [read(f) for f in outputs])
    return float((e @ target).mean()), float((e @ source).mean()), wer


def eer(same, different):
    """Equal error rate and its threshold: the score at which as many true pairs are rejected
    as false pairs accepted."""
    same, different = np.asarray(same), np.asarray(different)
    best = min(np.unique(np.concatenate([same, different])),
               key=lambda t: abs(np.mean(same < t) - np.mean(different >= t)))
    return (np.mean(same < best) + np.mean(different >= best)) / 2, float(best)
