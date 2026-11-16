"""Chapter 16's models: a speaker encoder trained contrastively on many synthetic voices, and
an AutoVC-style converter (a content encoder with a narrow bottleneck, a decoder given a
speaker embedding). Each run is trained once, cached under a stem over this file's text."""

import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from lab import audio, speech
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

HERE = Path(__file__).resolve()
CONFIGS = {
    "speaker": {"kind": "speaker", "steps": 1200},
    **{f"width{w}": {"kind": "convert", "width": w, "steps": 2000} for w in (1, 2, 4, 8, 16)},
}


def voices(n: int, seed: int):
    """n new synthetic speakers from lab.speech.make_speaker: nobody's voice."""
    return [speech.make_speaker(seed * 1000 + i) for i in range(n)]


@lru_cache(maxsize=1)
def stats():
    """One mean and one standard deviation of log-mel cells over 200 training utterances."""
    us = speech.corpus(200, seed=40)
    cells = np.concatenate([audio.log_mel(u.wave).ravel() for u in us])
    return float(cells.mean()), float(cells.std())


def mel(u) -> torch.Tensor:
    """(T, 40) normalised log-mel frames of an utterance."""
    mean, std = stats()
    return torch.tensor((audio.log_mel(u.wave).T - mean) / std, dtype=torch.float32)


def to_logmel(frames) -> np.ndarray:
    """(40, T) log-mel from normalised (T, 40) frames."""
    mean, std = stats()
    return np.asarray(frames, dtype=np.float64).T * std + mean


def convs(sizes, kernel=5):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Conv1d(a, b, kernel, padding=kernel // 2), nn.GELU()]
    return nn.Sequential(*layers[:-1])


class SpeakerEncoder(nn.Module):
    """Frames (B, T, 40) -> one unit vector of 64 per utterance: convolutions over time, then
    the mean and standard deviation of each channel over the frames."""

    def __init__(self, width=128, dim=64):
        super().__init__()
        self.net, self.out = convs((40, width, width, width)), nn.Linear(2 * width, dim)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        e = self.out(torch.cat([h.mean(2), h.std(2)], 1))
        return nn.functional.normalize(e, dim=1)


class Converter(nn.Module):
    """AutoVC's shape: the content is `width` numbers every 4 frames from a content encoder;
    the decoder hears the content, repeated to every frame, and a speaker embedding."""

    def __init__(self, width=4, hidden=192, dim=64, stride=4):
        super().__init__()
        self.stride = stride
        self.encoder = nn.Sequential(convs((40, hidden, hidden, hidden)), nn.GELU(),
                                     nn.Conv1d(hidden, width, stride, stride))
        self.decoder = convs((width + dim, hidden, hidden, hidden, 40))

    def content(self, x):
        """(B, T, 40) -> (B, width, T // 4): the bottleneck."""
        return self.encoder(x.transpose(1, 2))

    def forward(self, x, emb):
        c = self.content(x).repeat_interleave(self.stride, 2)
        s = emb[:, :, None].expand(-1, -1, c.shape[2])
        return self.decoder(torch.cat([c, s], 1)).transpose(1, 2)


def crops(frames, length, g):
    """One random crop of `length` frames from each (T, 40) tensor of a list, in order."""
    out = []
    for f in frames:
        s = int(torch.randint(f.shape[0] - length + 1, (1,), generator=g))
        out.append(f[s:s + length])
    return torch.stack(out)


@lru_cache(maxsize=1)
def speaker_data():
    """Four utterances of each of 300 new voices, for contrastive training."""
    return [[mel(speech.utterance(4 * i + k, v, (3, 5))) for k in range(4)]
            for i, v in enumerate(voices(300, seed=1))]


def train_speaker(config):
    torch.manual_seed(0)
    g, data = torch.Generator().manual_seed(0), speaker_data()
    model = SpeakerEncoder()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    log, start = [], time.process_time()
    for step in range(1, config["steps"] + 1):
        who = torch.randperm(len(data), generator=g)[:32].tolist()
        a = crops([data[i][k] for i in who for k in (0, 1)], 64, g)
        e = model(a).view(32, 2, -1)  # two crops of two utterances of each voice
        logits = 10 * e[:, 0] @ e[:, 1].T  # InfoNCE: the voice's other utterance is positive
        loss = nn.functional.cross_entropy(logits, torch.arange(32))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append([step, float(loss)])
    return model, log, time.process_time() - start


@lru_cache(maxsize=1)
def convert_data():
    """(frames, speaker embedding) for 200 utterances of each training speaker and 3 of each of
    200 new voices: the converter learns to rebuild them."""
    enc = speaker("speaker")[0]
    new = [
        speech.utterance(3 * i + k, v, (3, 5))
        for i, v in enumerate(voices(200, 2))
        for k in range(3)
    ]
    us = speech.corpus(1000, seed=41, n_words=(3, 6)) + new
    frames = [mel(u) for u in us]
    with torch.no_grad():
        embs = [enc(f[None])[0] for f in frames]
    return frames, embs


def train_convert(config):
    torch.manual_seed(0)
    g, (frames, embs) = torch.Generator().manual_seed(0), convert_data()
    model = Converter(config["width"])
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    log, start = [], time.process_time()
    for step in range(1, config["steps"] + 1):
        idx = torch.randint(len(frames), (16,), generator=g).tolist()
        x = crops([frames[i] for i in idx], 64, g)
        e = torch.stack([embs[i] for i in idx])
        loss = (model(x, e) - x).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append([step, float(loss)])
    return model, log, time.process_time() - start


def build(config):
    return SpeakerEncoder() if config["kind"] == "speaker" else Converter(config["width"])


def _stem(name):
    return f"vc-{name}-" + fingerprint(HERE, Path(speech.__file__), CONFIGS[name])


def _load(name):
    stem = _stem(name)
    cache = cached_run(stem, [sys.executable, str(HERE), name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = build(CONFIGS[name])
    model.load_state_dict(run["state"])
    return model.eval(), {"log": run["log"], "seconds": run["seconds"]}


def speaker(name="speaker"):
    """(SpeakerEncoder, {log, seconds}), trained once."""
    return _load(name)


def converter(width: int):
    """(Converter with that bottleneck width, {log, seconds}), trained once."""
    return _load(f"width{width}")


if __name__ == "__main__":
    name = sys.argv[1]
    config = CONFIGS[name]
    train = train_speaker if config["kind"] == "speaker" else train_convert
    model, log, seconds = train(config)
    atomic_save({"state": model.state_dict(), "log": log, "seconds": seconds},
                cache_dir() / f"{_stem(name)}.pt")
