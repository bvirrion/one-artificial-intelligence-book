"""Exercise 5: S3 speaking the 30 acceptance sentences with every predicted duration scaled by
0.6, 0.8, 1.0, 1.25 or 1.6: the recogniser's WER on the frames, and the length of the sound."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s03_model as m  # noqa: E402
from lab import asr, speech, tts  # noqa: E402
from s02_frontend import ids  # noqa: E402
from s04_run import load  # noqa: E402
from s05_join import read_mel  # noqa: E402


@torch.no_grad()
def say(model, text, speaker, scale):
    toks = torch.tensor([ids(text)])
    h, _ = model.encode(toks, torch.tensor([toks.shape[1]]))
    h = h + model.speaker(torch.tensor([m.SPEAKERS.index(speaker)]))[:, None]
    dur = torch.clamp(torch.round(scale * torch.expm1(model.duration(h))), min=0).long()
    dur[0, 0] = max(int(dur[0, 0]), 1)
    return tts.denormalise(model.decode(h, dur)[0])  # log-mel (40, T)


if __name__ == "__main__":
    model = load()[0]
    us = [speech.utterance(19_100 + i, "S3", (4, 4)) for i in range(30)]
    print("scale   WER      seconds a sentence")
    for scale in (0.6, 0.8, 1.0, 1.25, 1.6):
        mels = [say(model, u.text, "S3", scale) for u in us]
        wer = asr.wer([u.text for u in us], [read_mel(x) for x in mels])
        seconds = np.mean([x.shape[1] * 0.01 for x in mels])
        print(f"{scale:5.2f}   {100 * wer:5.1f}%   {seconds:5.2f}")
