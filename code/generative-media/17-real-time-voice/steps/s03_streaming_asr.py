"""Streaming recognition: chapter 12's CTC model fed 160 ms at a time, each chunk with 1 s of
past context, against the same model on whole utterances. WER on 40 turns of two speakers,
and the work left to do when the user stops."""

import numpy as np
import rt
from lab import asr

TURNS = [rt.turn(100 + i, ("S1", "S3")[i % 2]) for i in range(40)]
WAVES = [rt.speech_only(w, end) for w, _, end in TURNS]

if __name__ == "__main__":
    rt.warm_up()
    texts = [t for _, t, _ in TURNS]
    full, t_full = zip(*[rt.clock(rt.recognise, w) for w in WAVES], strict=True)
    stream = [rt.recognise(w, 16) for w in WAVES]
    last = [rt.clock(rt.recognise, w[: (16 + 100) * 160])[1] for w in WAVES]
    print(f"whole utterances: WER {100 * asr.wer(texts, full):.1f}%,"
          f" {np.mean(t_full):.4f} s of one thread each")
    print(f"chunks of 160 ms: WER {100 * asr.wer(texts, stream):.1f}%")
    print(f"one chunk with its context, all that is left when the user stops:"
          f" {np.mean(last):.4f} s")
    for t, a, b in list(zip(texts, full, stream, strict=True))[:3]:
        print(f"  '{t}' -> whole '{a}', chunks '{b}'")
