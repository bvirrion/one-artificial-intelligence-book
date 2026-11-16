"""Control: every predicted duration of the duration model divided by a speed, from 0.8 to
1.25; how long the sentences come out, and whether the recogniser still reads the words. Then
the time each model takes, one thread, a second of speech."""

import time

import numpy as np
import torch
from lab import asr, tts
from s05_free_running import recognise, sentences

if __name__ == "__main__":
    ctc, texts = asr.asr("ctc")[0], sentences(4)
    model = tts.tts("duration")[0]
    print("speed   seconds   recogniser WER")
    for speed in (0.8, 1.0, 1.25):
        outs = [model.synthesize(torch.tensor(tts.tokens(t)), speed)[0] for t in texts]
        wer = asr.wer(texts, [recognise(ctc, tts.denormalise(f)) for f in outs])
        seconds = np.mean([f.shape[0] for f in outs]) / 100
        print(f"{speed:5.2f}   {seconds:7.2f}   {100 * wer:13.1f}%")
    torch.manual_seed(0)
    for name in ("attention", "duration"):
        m = tts.tts(name)[0]
        start, frames = time.process_time(), 0
        for t in texts:
            frames += m.synthesize(torch.tensor(tts.tokens(t)))[0].shape[0]
        rtf = (time.process_time() - start) / (frames / 100)
        print(f"{name}: {rtf:.4f} s of one thread a second of speech")
