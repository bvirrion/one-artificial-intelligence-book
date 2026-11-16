"""A planted bug: someone sorts the front end's id table, for tidiness, and the model is not
retrained. Every id now names another token. The pipeline still runs and still speaks
fluently, in S3's voice; what does it say? The words are read off the model's frames (s07)."""

import numpy as np
from lab import asr, speech
from s02_frontend import VOCAB
from s04_run import load
from s05_join import hear, speak
from s06_accept import detail

NEW = tuple(sorted(VOCAB))  # the front end's table after the change


if __name__ == "__main__":
    model = load()[0]
    us = [speech.utterance(19_100 + i, "S3", (4, 4)) for i in range(30)]
    for label, vocab in (("same table", VOCAB), ("table changed", NEW)):
        waves = [speak(model, u.text, "S3", vocab=vocab) for u in us]
        heard = [hear(model, u.text, "S3", vocab) for u in us]
        wer = asr.wer([u.text for u in us], heard)
        print(f"{label:<14} WER on the frames {100 * wer:5.1f}%,"
              f" fine detail {np.mean([detail(w) for w in waves]):.3f},"
              f" '{us[0].text}' -> '{heard[0]}'")
