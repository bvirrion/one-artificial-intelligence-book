"""Chunk size and lookahead against accuracy and delay: chunks of 80 to 640 ms with 1 s of
past context, then 160-ms chunks that also see 160 to 640 ms of the future. The last word is
known half a chunk plus the lookahead after the user stops, plus the time to read it."""

import numpy as np
import rt
from lab import asr
from s03_streaming_asr import TURNS, WAVES

if __name__ == "__main__":
    rt.warm_up()
    texts = [t for _, t, _ in TURNS]
    print("chunk ms   lookahead ms   WER      read one chunk s   expected delay s")
    for chunk, right in ((8, 0), (16, 0), (32, 0), (64, 0), (16, 16), (16, 32), (16, 64)):
        hyps = [rt.recognise(w, chunk, right=right) for w in WAVES]
        # one step of streaming reads the new chunk with its past and future context
        size = (chunk + 100 + right) * 160
        cost = np.mean([rt.clock(rt.recognise, w[:size])[1] for w in WAVES])
        delay = (chunk / 2 + right) * rt.FRAME + cost
        print(f"{10 * chunk:8d}   {10 * right:12d}   {100 * asr.wer(texts, hyps):5.1f}%"
              f"   {cost:16.4f}   {delay:16.3f}")
