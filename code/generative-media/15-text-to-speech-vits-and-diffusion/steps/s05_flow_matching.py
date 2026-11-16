"""The same denoiser trained by flow matching (cached): it learns the velocity from noise to
frames along straight paths, and Euler steps follow it."""

import torch
from lab import asr, tts
from s03_variance_back import evaluate, generate, real_detail

if __name__ == "__main__":
    ctc, base = asr.asr("ctc")[0], tts.tts("duration")[0]
    flow, run = tts.tts15("flow")
    print(
        f"flow matching: loss {run['log'][-1][1]:.4f} at step {run['log'][-1][0]},"
        f" {run['seconds'] / 60:.1f} min on one thread"
    )
    v_real = real_detail()
    print("Euler steps   detail (of real)   WER     s a second of speech")
    for steps in (4, 10, 25):
        v, wer, rtf = evaluate(
            lambda t, n=steps: generate(
                flow, "flow", base.synthesize(torch.tensor(tts.tokens(t)))[0], n
            ),
            ctc,
        )
        print(f"{steps:11d}   {v:8.3f} ({v / v_real:.2f})   {100 * wer:5.1f}%   {rtf:8.3f}")
