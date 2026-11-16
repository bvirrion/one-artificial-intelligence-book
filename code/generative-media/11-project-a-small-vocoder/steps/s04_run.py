"""The run: 4,000 steps of the STFT loss, then 3,000 with the discriminators as well, logged
every 100 steps; trained once in a child process and cached."""
import hashlib
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import audio, speech, vocoder
from lab.stepruns import trained

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
import s02_data  # noqa: E402
import s03_model as m  # noqa: E402


def train(name, version, data="speech"):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    if data == "speech":
        waves, mels = s02_data.training_data()
        new = speech.corpus(4, seed=51, speakers=speech.SPEAKERS, split="test")
        check = [u.wave for u in new]
    else:
        (waves, mels), test = s02_data.ljspeech()
        check = test[:4]
    model, disc = m.parts()
    opt = torch.optim.AdamW(model.parameters(), m.LR, betas=m.BETAS)
    opt_d = torch.optim.AdamW(disc.parameters(), m.LR, betas=m.BETAS)
    log, start = [], time.time()
    for step in range(1, m.STFT_STEPS + m.GAN_STEPS + 1):
        x, y = vocoder.batch(waves, mels, gen)
        fake = model(x)
        recon = vocoder.stft_loss(fake, y)
        adv, fm, d_loss = torch.zeros(()), torch.zeros(()), 0.0
        if step > m.STFT_STEPS:  # the discriminators first, on detached output
            outs = disc(torch.cat([y, fake.detach()]))
            d = sum(((o[:len(y)] - 1) ** 2).mean() + (o[len(y):] ** 2).mean() for o, _ in outs)
            opt_d.zero_grad()
            d.backward()
            opt_d.step()
            real_outs, fake_outs = disc(y), disc(fake)
            adv = sum(((o - 1) ** 2).mean() for o, _ in fake_outs)
            fm, d_loss = vocoder.feature_matching(real_outs, fake_outs), float(d.detach())
        loss = recon + m.WEIGHTS["adversarial"] * adv + m.WEIGHTS["feature matching"] * fm
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            losses = [float(recon), float(adv), float(fm), d_loss]
            log.append([step, *losses, score(model, check)])
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


def score(model, waves):
    """Mean spectral convergence of the generator's output on waves (numpy float arrays)."""
    sc = [audio.spectral_convergence(np.abs(audio.stft(w)),
                                     np.abs(audio.stft(vocoder.synthesize(model, w))))
          for w in waves]
    return float(np.mean(sc))


# The training runs: about 35 minutes for each data set, once, then from the cache.
def version():
    used = (s02_data.training_data, s02_data.ljspeech, m.parts)
    fixed = (m.WEIGHTS, m.STFT_STEPS, m.GAN_STEPS, m.LR, m.BETAS)
    text = "".join(map(inspect.getsource, used)) + repr(fixed)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load(data="speech"):
    run = trained(__file__, f"vocoder-{data}", version(), data)
    model = vocoder.Generator()
    model.load_state_dict(run["state"])
    return model.eval(), run


if __name__ == "__main__":
    model, run = load()
    print("step   STFT loss   adversarial   feature matching   discriminators   check SC")
    for step, recon, adv, fm, d, sc in run["log"][4::5]:
        print(f"{step:4d}   {recon:9.3f}   {adv:11.3f}   {fm:16.3f}   {d:14.3f}   {sc:8.3f}")
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
