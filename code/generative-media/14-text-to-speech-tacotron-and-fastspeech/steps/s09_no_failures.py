"""The duration model on the same sentences: it cannot skip, repeat or fail to stop, since
every token gets its frames by construction. The recogniser's WER on its frames against
attention's; and the 16-word sentences synthesised four words at a time, then joined."""

import numpy as np
import torch
from lab import asr, tts
from s05_free_running import LENGTHS, free_run, recognise, sentences

if __name__ == "__main__":
    ctc = asr.asr("ctc")[0]
    attention, duration = tts.tts("attention")[0], tts.tts("duration")[0]
    print("words   attention: WER   duration: WER")
    for n in LENGTHS:
        texts = sentences(n)
        wer_a = free_run(attention, ctc, texts)[2]
        outs = [duration.synthesize(torch.tensor(tts.tokens(t)))[0] for t in texts]
        wer_d = asr.wer(texts, [recognise(ctc, tts.denormalise(f)) for f in outs])
        print(f"{n:5d}   {100 * wer_a:15.1f}%   {100 * wer_d:12.1f}%")
    texts = sentences(16)
    joined = []
    for t in texts:
        words = t.rstrip(".?").split()
        parts = [" ".join(words[i : i + 4]) + "." for i in range(0, 16, 4)]
        outs = [duration.synthesize(torch.tensor(tts.tokens(p)))[0] for p in parts]
        joined.append(np.concatenate([tts.denormalise(o) for o in outs], axis=1))
    wer = asr.wer(texts, [recognise(ctc, m) for m in joined])
    print(f"16 words, four at a time, joined: duration WER {100 * wer:.1f}%")
