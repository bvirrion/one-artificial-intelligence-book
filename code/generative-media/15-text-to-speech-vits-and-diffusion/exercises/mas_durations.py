"""Exercise 5: the durations MAS finds with the trained VITS-like model on 50 new sentences, by
kind of sound, against lab.speech's truth."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
from lab import audio, speech, tts  # noqa: E402
from s08_end_to_end import found_durations  # noqa: E402

if __name__ == "__main__":
    model = tts.tts15("vits")[0]
    errors = {"vowel": [], "consonant": [], "silence": []}
    for u in tts.corpus(50, seed=60):
        true = tts.durations(u, audio.log_mel(u.wave).shape[1])
        found = found_durations(model, u)
        for t, a, b in zip(tts.tokens(u.text), true, found, strict=True):
            name = tts.TOKENS[t]
            kind = "vowel" if name in speech.VOWELS else None
            kind = kind or ("silence" if name in ("<s>", ".", "?") else None)
            kind = kind or ("consonant" if name in speech.PHONEMES else None)
            if kind:
                errors[kind].append(b - a)
    for kind, e in errors.items():
        e = np.array(e)
        print(
            f"{kind:<10} {len(e):4d} tokens: mean error {e.mean():+5.2f} frames,"
            f" mean |error| {np.abs(e).mean():5.2f}"
        )
