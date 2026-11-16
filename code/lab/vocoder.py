"""Neural vocoders from log-mel frames to 16 kHz waveforms (Book 13, chapters 10 and 11).

Generator: a stack of transposed convolutions that upsamples 40-band log-mel frames by the hop,
160 = 8 x 5 x 4, each followed by a residual block of dilated convolutions. PeriodDiscriminator
and MultiPeriodDiscriminator (the periods 2, 3, 5, 7 and 11 of HiFi-GAN, with far fewer
channels). stft_loss: spectral convergence plus log-magnitude L1 at three resolutions (Parallel
WaveGAN's multi-resolution STFT loss). feature_matching: L1 between the discriminators' feature
maps on real and generated audio. The data are lab.speech utterances; nothing is downloaded.

train_vocoder(config) trains one generator and returns its state and log; vocoder(name)
returns a named generator, trained once in a pinned child process and cached
(python -m lab.vocoder name).
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab import audio, speech
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint

HOP = audio.HOP
N_MELS = audio.N_MELS
FRAMES = 64  # frames per training segment: 64 x 160 = 10,240 samples, 0.64 s
RESOLUTIONS = ((512, 50, 240), (1024, 120, 600), (256, 25, 120))  # (n_fft, hop, window)
LOG_FLOOR = 1e-3  # magnitudes below it count as equal in the log term: 80 dB under a loud bin


def features(wave) -> torch.Tensor:
    """(N_MELS, frames) float32 log-mel of a waveform, lab.audio's conventions."""
    return torch.tensor(audio.log_mel(np.asarray(wave, dtype=np.float64)), dtype=torch.float32)


def _padding(kernel: int, stride: int) -> tuple[int, int]:
    """padding and output_padding that make a transposed convolution stride times longer."""
    pad = (kernel - stride + 1) // 2
    return pad, 2 * pad - (kernel - stride)


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilations=(1, 3)):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(channels, channels, 3, dilation=d, padding=d)
                                   for d in dilations)

    def forward(self, x):
        for conv in self.convs:
            x = x + conv(F.leaky_relu(x, 0.1))
        return x


class Generator(nn.Module):
    """(batch, N_MELS, frames) log-mel -> (batch, 1, frames * 160) waveform in (-1, 1)."""

    def __init__(self, channels: int = 64, strides=(8, 5, 4), kernels=None):
        super().__init__()
        kernels = tuple(2 * s for s in strides) if kernels is None else tuple(kernels)
        self.pre = nn.Conv1d(N_MELS, channels, 7, padding=3)
        self.ups, self.blocks = nn.ModuleList(), nn.ModuleList()
        for i, (s, k) in enumerate(zip(strides, kernels, strict=True)):
            pad, extra = _padding(k, s)
            c_in, c_out = channels // 2 ** i, channels // 2 ** (i + 1)
            self.ups.append(nn.ConvTranspose1d(c_in, c_out, k, stride=s, padding=pad,
                                               output_padding=extra))
            self.blocks.append(ResBlock(c_out))
        self.post = nn.Conv1d(channels // 2 ** len(strides), 1, 7, padding=3)

    def forward(self, mel):
        x = self.pre(mel)
        for up, block in zip(self.ups, self.blocks, strict=True):
            x = block(up(F.leaky_relu(x, 0.1)))
        return torch.tanh(self.post(F.leaky_relu(x, 0.1)))


class PeriodDiscriminator(nn.Module):
    """Folds the waveform into rows of `period` samples and judges each column with 2-D
    convolutions."""

    def __init__(self, period: int, channels=(16, 32, 64, 64)):
        super().__init__()
        self.period = period
        sizes = (1, *channels)
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, (5, 1), (3 if i < len(channels) - 1 else 1, 1), padding=(2, 0))
            for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)))
        self.post = nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0))

    def forward(self, wave):
        b, c, t = wave.shape
        if t % self.period:
            wave = F.pad(wave, (0, self.period - t % self.period), mode="reflect")
        x = wave.view(b, c, -1, self.period)
        feats = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList(PeriodDiscriminator(p) for p in periods)

    def forward(self, wave):
        """A list of (logits, feature maps), one per period."""
        return [d(wave) for d in self.discriminators]


def stft_loss(fake, real, resolutions=RESOLUTIONS, floor=LOG_FLOOR):
    """Mean over resolutions of spectral convergence plus mean |log magnitude difference|, the
    magnitudes floored at `floor` before the log."""
    fake, real = fake.reshape(-1, fake.shape[-1]), real.reshape(-1, real.shape[-1])
    total = 0.0
    for n_fft, hop, win in resolutions:
        window = torch.hann_window(win, dtype=real.dtype)
        f, r = (torch.stft(x, n_fft, hop, win, window, return_complex=True).abs()
                .clamp(min=floor) for x in (fake, real))
        convergence = torch.linalg.norm(r - f) / torch.linalg.norm(r)
        total = total + convergence + (r.log() - f.log()).abs().mean()
    return total / len(resolutions)


def feature_matching(real_outputs, fake_outputs):
    """Mean L1 between the feature maps of real and generated audio, every layer and period."""
    pairs = zip(real_outputs, fake_outputs, strict=True)
    losses = [(r.detach() - f).abs().mean() for (_, rf), (_, ff) in pairs
              for r, f in zip(rf, ff, strict=True)]
    return sum(losses) / len(losses)


def training_set(n: int = 240, seed: int = 21):
    """n utterances of the five training speakers: their waveforms and log-mel features."""
    utterances = speech.corpus(n, seed=seed)
    waves = [torch.tensor(u.wave, dtype=torch.float32) for u in utterances]
    return waves, [features(w.numpy()) for w in waves]


def batch(waves, mels, generator, size: int = 8, frames: int = FRAMES):
    """size aligned random crops: features (size, 40, frames), audio (size, 1, frames x 160)."""
    xs, ys = [], []
    while len(xs) < size:
        i = int(torch.randint(len(waves), (1,), generator=generator))
        if mels[i].shape[1] <= frames:
            continue
        t = int(torch.randint(mels[i].shape[1] - frames, (1,), generator=generator))
        xs.append(mels[i][:, t:t + frames])
        ys.append(waves[i][t * HOP:(t + frames) * HOP])
    return torch.stack(xs), torch.stack(ys)[:, None]


def synthesize(model, wave):
    """The generator's waveform for the features of `wave`, trimmed to its length (numpy)."""
    with torch.no_grad():
        out = model(features(wave)[None])[0, 0].numpy().astype(np.float64)
    return out[:len(wave)]


VALIDATION = speech.corpus(4, seed=77)


def validate(model) -> float:
    """Spectral convergence (lab.audio) of the generator's output on 4 fixed new utterances."""
    scores = []
    for u in VALIDATION:
        y = synthesize(model, u.wave)
        true, made = np.abs(audio.stft(u.wave)), np.abs(audio.stft(y))
        scores.append(audio.spectral_convergence(true, made))
    return float(np.mean(scores))


def scores(rebuild, utterances=VALIDATION) -> dict:
    """Mean over utterances of three measures of rebuild(wave) against the wave: spectral
    convergence, log-mel error (mean absolute difference, nats) and the level above 4 kHz
    against the original's (dB, energy ratio)."""
    sc, mel, high = [], [], []
    for u in utterances:
        x = np.asarray(u.wave, dtype=np.float64)
        y = np.asarray(rebuild(x), dtype=np.float64)[:len(x)]
        sx, sy = np.abs(audio.stft(x)), np.abs(audio.stft(y))
        sc.append(audio.spectral_convergence(sx, sy))
        mel.append(float(np.abs(audio.log_mel(x) - audio.log_mel(y)).mean()))
        top = slice(4000 * audio.N_FFT // audio.SR, None)
        high.append(10 * np.log10((sy[top] ** 2).sum() / (sx[top] ** 2).sum()))
    return {"sc": float(np.mean(sc)), "mel": float(np.mean(mel)),
            "high_db": float(np.mean(high))}


class VowelRule:
    """Chapter 8's nearest-centroid vowel rule: mean-removed log-mel frames (25 ms, 40 bands)
    inside vowels, centroids from n utterances of the training speakers."""

    def __init__(self, n: int = 60, seed: int = 1):
        xs, ys = [], []
        for u in speech.corpus(n, seed=seed):
            x, y = self.frames(u.wave, u.alignment)
            xs.append(x)
            ys.append(y)
        x, y = np.concatenate(xs), np.concatenate(ys)
        self.centroids = np.stack([x[y == v].mean(axis=0) for v in range(len(speech.VOWELS))])

    @staticmethod
    def frames(wave, alignment):
        feats = audio.log_mel(np.asarray(wave, dtype=np.float64))
        idx = [(k, speech.VOWELS.index(p)) for p, s, e in alignment if p in speech.VOWELS
               for k in range(round(100 * s) + 1, round(100 * e))]
        x = feats[:, [k for k, _ in idx]].T
        return x - x.mean(axis=1, keepdims=True), np.array([v for _, v in idx])

    def right(self, wave, alignment) -> tuple[int, int]:
        """(frames labelled right, vowel frames) for a waveform with a known alignment."""
        x, y = self.frames(wave, alignment)
        guess = np.argmin(((x[:, None] - self.centroids[None]) ** 2).sum(axis=2), axis=1)
        return int((guess == y).sum()), len(y)


CONFIGS = {
    "stft": {"loss": "stft", "steps": 3000},
    "gan": {"loss": "gan", "steps": 2000, "init": "stft"},
}


def train_vocoder(config: dict, init_state=None) -> dict:
    """Train a Generator. config: loss ("l1", "stft" or "gan"), steps, lr (1e-3), seed (0),
    kernels, floor (LOG_FLOOR), d_lr_scale (1.0), lambda_fm (2.0), lambda_adv (1.0), log_every
    (100). A "gan" run adds a
    MultiPeriodDiscriminator, least-squares adversarial losses and feature matching to the STFT
    loss. Returns the generator's state, the log (step, generator loss, discriminator loss,
    validation spectral convergence) and the seconds taken."""
    seed, steps, kind = config.get("seed", 0), config["steps"], config["loss"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    waves, mels = training_set()
    model = Generator(kernels=config.get("kernels"))
    if init_state is not None:
        model.load_state_dict(init_state)
    lr = config.get("lr", 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr, betas=(0.8, 0.99))
    if kind == "gan":
        disc = MultiPeriodDiscriminator()
        d_lr = lr * config.get("d_lr_scale", 1.0)
        opt_d = torch.optim.AdamW(disc.parameters(), d_lr, betas=(0.8, 0.99))
    log, start = [], time.time()
    for step in range(1, steps + 1):
        x, y = batch(waves, mels, gen)
        fake = model(x)
        d_loss = 0.0
        if kind == "gan":
            outs = disc(torch.cat([y, fake.detach()]))
            d = sum(((o[:len(y)] - 1) ** 2).mean() + (o[len(y):] ** 2).mean() for o, _ in outs)
            opt_d.zero_grad()
            d.backward()
            opt_d.step()
            d_loss = float(d.detach())
        if kind == "l1":
            loss = (fake - y).abs().mean()
        else:
            loss = stft_loss(fake, y, floor=config.get("floor", LOG_FLOOR))
        if kind == "gan":
            real_outs, fake_outs = disc(y), disc(fake)
            adv = sum(((o - 1) ** 2).mean() for o, _ in fake_outs)
            fm = feature_matching(real_outs, fake_outs)
            loss = loss + config.get("lambda_adv", 1.0) * adv
            loss = loss + config.get("lambda_fm", 2.0) * fm
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % config.get("log_every", 100) == 0:
            log.append([step, float(loss.detach()), d_loss, validate(model)])
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


def _stem(name: str) -> str:
    from pathlib import Path
    here = Path(__file__).resolve()
    parts = [here, here.parent / "audio.py", here.parent / "speech.py"]
    init = CONFIGS[name].get("init")
    return f"vocoder-{name}-" + fingerprint(*parts, CONFIGS[name], _stem(init) if init else "")


def vocoder(name: str):
    """(Generator in eval mode, {log, seconds}) for a name of CONFIGS, trained once."""
    stem = _stem(name)
    cache = cached_run(stem, [sys.executable, "-m", "lab.vocoder", name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = Generator(kernels=CONFIGS[name].get("kernels"))
    model.load_state_dict(run["state"])
    return model.eval(), {"log": run["log"], "seconds": run["seconds"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    name = sys.argv[1]
    init = CONFIGS[name].get("init")
    state = vocoder(init)[0].state_dict() if init else None
    result = train_vocoder(CONFIGS[name], state)
    atomic_save(result, cache_dir() / f"{_stem(name)}.pt")
    print(json.dumps({"name": name, "seconds": result["seconds"], "last": result["log"][-1]}))
