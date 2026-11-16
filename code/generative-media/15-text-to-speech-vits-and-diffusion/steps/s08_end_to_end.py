"""A small VITS-like model (cached): no durations given, MAS finds them during training from
the posterior's latents and the text's priors. How close the found durations come to
lab.speech's truth, and what the model writes."""

import numpy as np
import torch
from lab import asr, audio, tts
from s03_variance_back import evaluate, real_detail


def found_durations(model, u):
    """The durations MAS finds for utterance u under the trained model (posterior mean)."""
    e = tts.example(u)
    with torch.no_grad():
        _, mu, logs = model.encode_text(e["tokens"][None], torch.tensor([len(e["tokens"])]))
        z = model.post(e["mel"].T[None]).chunk(2, 1)[0][0].T
        ll = -0.5 * (((z[None] - mu[0][:, None]) / logs[0].exp()[:, None]) ** 2).sum(-1)
        ll = ll - logs[0].sum(-1)[:, None]
    return np.bincount(tts.mas(ll.numpy()), minlength=len(e["tokens"]))


if __name__ == "__main__":
    model, run = tts.tts15("vits")
    print("step   loss    recon   KL/dim   duration")
    for step, loss, recon, kl, dl in run["log"][4::5]:
        print(f"{step:4d}   {loss:.3f}   {recon:.3f}   {kl / model.z:.3f}    {dl:.3f}")
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    errors = []
    for u in tts.corpus(50, seed=60):
        true = np.array(tts.durations(u, audio.log_mel(u.wave).shape[1]))
        errors.append(np.abs(found_durations(model, u) - true))
    errors = np.concatenate(errors)
    print(
        f"MAS durations against the truth, 50 new sentences: mean |error| {errors.mean():.2f}"
        f" frames, {100 * np.mean(errors <= 1):.1f}% within one frame"
    )
    v_real = real_detail()
    v, wer, rtf = evaluate(lambda t: model.synthesize(tts.tokens(t))[0], asr.asr("ctc")[0])
    print(
        f"synthesis (temperature 0.667): detail {v:.3f} ({v / v_real:.2f} of real),"
        f" WER {100 * wer:.1f}%, {rtf:.3f} s a second"
    )
