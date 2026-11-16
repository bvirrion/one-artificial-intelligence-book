"""The cost of a spoken turn, measured on a shared laptop, one thread: the cascade (recogniser,
then the text model) against the shared model (the units, then the model), on 50 sentences,
answering 'how many words?'."""
import time

import numpy as np
from lab import asr
from shared import AUDIO, answer, chapter_23, load, row

if __name__ == "__main__":
    alm = chapter_23()
    utts = alm.TEST[:50]
    recogniser = asr.asr("ctc")[0]
    cascade, tok, _ = load("cascade")
    shared, _, _ = load("shared-50")
    times = {"cascade": [], "shared": []}
    for u in utts:
        t = time.perf_counter()
        text = asr.ctc_greedy(asr.logits(recogniser, [u.wave])[0])
        answer(cascade, tok, row(tok, 0, 0, f"{text} how many words?"))
        times["cascade"].append(time.perf_counter() - t)
        t = time.perf_counter()
        units = alm.inputs("units", [u])[0]
        turn = row(tok, AUDIO, len(units), "how many words?", None, "audio", units)
        answer(shared, tok, turn)
        times["shared"].append(time.perf_counter() - t)
    for name, ts in times.items():
        print(f"{name:<8} {1000 * np.median(ts):6.1f} ms a turn (median of 50)")
