"""Steps against quality: the same denoiser sampled with 4, 10, 25 and 100 DDIM steps. Each
step is one call of the denoiser over every frame."""

import torch
from lab import asr, tts
from s03_variance_back import evaluate, generate, real_detail

STEPS = (4, 10, 25, 100)

if __name__ == "__main__":
    ctc, base = asr.asr("ctc")[0], tts.tts("duration")[0]
    denoiser = tts.tts15("diffusion")[0]
    v_real = real_detail()
    print("DDIM steps   detail (of real)   WER     s a second of speech")
    for steps in STEPS:
        v, wer, rtf = evaluate(
            lambda t, n=steps: generate(
                denoiser, "diffusion", base.synthesize(torch.tensor(tts.tokens(t)))[0], n
            ),
            ctc,
        )
        print(f"{steps:10d}   {v:8.3f} ({v / v_real:.2f})   {100 * wer:5.1f}%   {rtf:8.3f}")
