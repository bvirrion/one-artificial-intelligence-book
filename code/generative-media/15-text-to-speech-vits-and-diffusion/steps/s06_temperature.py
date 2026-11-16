"""Temperature: the starting noise scaled by 0, 0.5, 0.7 and 1 (25 DDIM steps). Fine detail,
WER, and variety: how much three samples of the same sentence differ, frame by frame."""

import numpy as np
import torch
from lab import asr, tts
from s01_condition import detail
from s03_variance_back import TEXTS, generate, real_detail, recognise

if __name__ == "__main__":
    ctc, base = asr.asr("ctc")[0], tts.tts("duration")[0]
    denoiser = tts.tts15("diffusion")[0]
    conds = [base.synthesize(torch.tensor(tts.tokens(t)))[0] for t in TEXTS[:10]]
    v_real = real_detail()
    print("temperature   detail (of real)   WER     spread between samples")
    for temp in (0.0, 0.5, 0.7, 1.0):
        samples = [
            [generate(denoiser, "diffusion", c, 25, temp, seed) for c in conds]
            for seed in range(3)
        ]
        v = np.mean([detail(f) for f in samples[0]])
        wer = asr.wer(TEXTS[:10], [recognise(ctc, f) for f in samples[0]])
        spread = np.mean(
            [float(torch.stack(fs).std(0).mean()) for fs in zip(*samples, strict=True)]
        )
        print(f"{temp:11.1f}   {v:8.3f} ({v / v_real:.2f})   {100 * wer:5.1f}%   {spread:.3f}")
