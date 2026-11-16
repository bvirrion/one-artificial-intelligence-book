"""Durations as targets: frames per token from lab.speech's exact alignment, by kind of sound;
and what the duration model predicts for new sentences, against the truth."""

import numpy as np
import torch
from lab import audio, speech, tts

if __name__ == "__main__":
    by_kind = {"vowel": [], "consonant": [], "silence": []}
    for u in tts.corpus(200, seed=0):
        toks = tts.tokens(u.text)
        for t, d in zip(toks, tts.durations(u, audio.log_mel(u.wave).shape[1]), strict=True):
            name = tts.TOKENS[t]
            kind = "vowel" if name in speech.VOWELS else None
            kind = kind or ("silence" if name in ("<s>", ".", "?") else None)
            kind = kind or ("consonant" if name in speech.PHONEMES else None)
            if kind:
                by_kind[kind].append(d)
    for kind, ds in by_kind.items():
        print(
            f"{kind:<10} {len(ds):5d} tokens: mean {np.mean(ds):5.1f} frames,"
            f" sd {np.std(ds):4.1f}"
        )
    model, _ = tts.tts("duration")
    errors, totals = [], []
    for u in tts.corpus(50, seed=60):
        true = tts.durations(u, audio.log_mel(u.wave).shape[1])
        _, pred = model.synthesize(torch.tensor(tts.tokens(u.text)))
        errors += list(np.abs(pred.numpy() - np.array(true)))
        totals.append(int(pred.sum()) / sum(true))
    print(
        f"predicted durations, 50 new sentences: mean |error| {np.mean(errors):.2f} frames,"
        f" total length {np.mean(totals):.3f} of the truth"
    )
