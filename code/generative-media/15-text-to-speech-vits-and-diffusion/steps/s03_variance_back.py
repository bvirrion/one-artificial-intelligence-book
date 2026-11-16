"""Generation instead of regression: the diffusion decoder, 100 DDIM steps from pure noise,
conditioned on the duration model's frames at synthesis (predicted durations). Fine detail
and the recogniser's WER, against real speech and against chapter 14."""

import time

import numpy as np
import torch
from lab import asr, diffusion, flowmatch, tts
from s01_condition import detail

TEXTS = [u.text for u in tts.corpus(30, seed=70, n_words=(4, 4))]  # chapter 14's s10 sentences
SCHEDULE = diffusion.linear_schedule()


def recognise(ctc, frames):
    """Chapter 12's recogniser on (T, 40) normalised frames, as chapter 14 read them."""
    logmel = tts.denormalise(frames)
    f = (logmel - logmel.mean(axis=1, keepdims=True)) / (
        logmel.std(axis=1, keepdims=True) + 1e-5
    )
    with torch.no_grad():
        lp, n = ctc(torch.tensor(f, dtype=torch.float32)[None], torch.tensor([f.shape[1]]))
    return asr.ctc_greedy(lp[0, : int(n[0])])


def generate(model, kind, cond, steps, temperature=1.0, seed=0):
    """Frames (T, 40) from noise of scale `temperature`, by DDIM (eta 0) or Euler steps."""
    g = torch.Generator().manual_seed(seed)
    start = temperature * torch.randn((1, *cond.shape), generator=g)
    if kind == "diffusion":
        x = diffusion.ddim_sample(
            model, SCHEDULE, start.shape, g, steps, cond=cond[None], x_T=start
        )
    else:
        x = flowmatch.ode_sample(model, start.shape, g, steps, cond=cond[None], x_init=start)
    return x[0]


def real_detail():
    """The fine detail of real S1 speech of TEXTS: chapter 14's 1.100."""
    real = tts.corpus(30, seed=70, n_words=(4, 4))
    return np.mean([detail(tts.normalise(tts.audio.log_mel(u.wave))) for u in real])


def evaluate(make, ctc):
    """(fine detail, WER, seconds of one thread per second of speech) of make(text)."""
    start, frames = time.process_time(), [make(t) for t in TEXTS]
    seconds = time.process_time() - start
    hyps = [recognise(ctc, f) for f in frames]
    speech = sum(f.shape[0] for f in frames) / 100
    return np.mean([detail(f) for f in frames]), asr.wer(TEXTS, hyps), seconds / speech


if __name__ == "__main__":
    ctc, base = asr.asr("ctc")[0], tts.tts("duration")[0]
    denoiser = tts.tts15("diffusion")[0]
    cond = lambda t: base.synthesize(torch.tensor(tts.tokens(t)))[0]  # noqa: E731
    v_real = real_detail()
    print(f"real speech      detail {v_real:.3f}")
    rows = {
        "chapter 14": cond,
        "diffusion, 100": lambda t: generate(denoiser, "diffusion", cond(t), 100),
    }
    for name, make in rows.items():
        v, wer, rtf = evaluate(make, ctc)
        print(
            f"{name:<16} detail {v:.3f} ({v / v_real:.2f} of real), WER {100 * wer:5.1f}%,"
            f" {rtf:.3f} s a second"
        )
