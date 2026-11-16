"""The speech codec's training data: 400 sentences of chapter 12's invented language, spoken by
the five training speakers (lab.codec trains on training_waves)."""
from lab import speech


def training_waves(n, seed=0):
    return [u.wave for u in speech.corpus(n, 23_100 + seed)]
