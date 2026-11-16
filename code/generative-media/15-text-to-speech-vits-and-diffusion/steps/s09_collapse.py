"""The KL term 100 times heavier (cached run): the posterior has every reason to say nothing.
How much the latent still carries, and what the decoder writes."""

import numpy as np
import torch
from lab import asr, audio, tts
from s03_variance_back import evaluate, real_detail


def latent_use(model, utterances):
    """Mean standard deviation over time of the posterior means, per latent dimension: near
    zero when the latent no longer depends on the frames."""
    out = []
    with torch.no_grad():
        for u in utterances:
            mel = tts.normalise(audio.log_mel(u.wave))
            out.append(float(model.post(mel.T[None]).chunk(2, 1)[0][0].std(1).mean()))
    return np.mean(out)


if __name__ == "__main__":
    ctc, test = asr.asr("ctc")[0], tts.corpus(20, seed=60)
    v_real = real_detail()
    print("KL weight   KL/dim   latent spread   detail (of real)   WER")
    for name in ("vits", "vits_heavy_kl"):
        model, run = tts.tts15(name)
        v, wer, _ = evaluate(lambda t, m=model: m.synthesize(tts.tokens(t))[0], ctc)
        print(
            f"{tts.CONFIGS15[name]['kl']:9.0f}   {run['log'][-1][3] / model.z:6.3f}"
            f"   {latent_use(model, test):13.3f}   {v:8.3f} ({v / v_real:.2f})"
            f"   {100 * wer:5.1f}%"
        )
