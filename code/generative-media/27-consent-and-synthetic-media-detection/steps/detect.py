"""Chapter 27's synthetic-media detector: real clips from lab.speech, fakes made by passing the
same sentences through a generator that rebuilds speech from its spectrogram, and a small CNN
reading the first 0.96 s of each as a log-mel image."""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import audio, codec, speech, vocoder
from lab.stepruns import trained
from sklearn.metrics import roc_auc_score
from torch import nn

CHAPTERS = Path(__file__).resolve().parents[2]
SAMPLES = 96 * audio.HOP  # 0.96 s: 96 log-mel frames


def train(name, *args):
    """'clips': (real, fake) crops of n sentences through one generator; otherwise a detector
    trained on the clips of the generators named in args."""
    if name == "clips":
        generator, n, seed = args
        rebuild = generators()[generator]
        real, fake = [], []
        for u in speech.corpus(n, seed, speakers=speech.SPEAKERS, n_words=(4, 6)):
            real.append(u.wave[:SAMPLES])
            fake.append(rebuild(u.wave)[:SAMPLES])
        return {"real": torch.tensor(np.array(real), dtype=torch.float32),
                "fake": torch.tensor(np.array(fake), dtype=torch.float32)}
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(27)
    x, y = labelled([clips(gen, "train") for gen in args])
    model, start = Detector(), time.time()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(600):
        idx = torch.randint(len(x), (32,), generator=g)
        loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"state": model.state_dict(), "seconds": time.time() - start}


class Detector(nn.Module):
    """Wave -> logit of 'synthetic', from its log-mel crop less the crop's mean."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 1))

    def forward(self, wave):
        mel = audio.torch_log_mel(wave)[..., :96]
        return self.net((mel - mel.mean((-2, -1), keepdim=True))[:, None])[:, 0]


def labelled(sets):
    real = torch.cat([s["real"] for s in sets])
    fake = torch.cat([s["fake"] for s in sets])
    return torch.cat([real, fake]), torch.cat([torch.zeros(len(real)), torch.ones(len(fake))])


def generators():
    """Name -> function rebuilding a wave from its spectrogram, trimmed to its length."""
    spec = importlib.util.spec_from_file_location(
        "s04_run", CHAPTERS / "11-project-a-small-vocoder/steps/s04_run.py")
    sys.path.insert(0, str(CHAPTERS / "11-project-a-small-vocoder/steps"))
    ch11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ch11)
    small = ch11.load("speech")[0]
    gan, plain = vocoder.vocoder("gan")[0], vocoder.vocoder("stft")[0]
    data = CHAPTERS / "23-audio-inside-language-models/steps/speech_data.py"
    speech_codec = codec.codec("init", data)[0]

    def griffin_lim(w):
        mag = np.abs(audio.stft(w))
        return audio.griffin_lim(mag, n_iter=32, momentum=0.99, length=len(w))

    def round_trip(w):
        codes = codec.rvq_encode(speech_codec, w)
        return codec.rvq_decode(speech_codec, codes)[: len(w)].astype(np.float64)

    return {"gan": lambda w: vocoder.synthesize(gan, w),
            "ch11": lambda w: vocoder.synthesize(small, w),
            "stft": lambda w: vocoder.synthesize(plain, w),
            "codec": round_trip, "griffin-lim": griffin_lim}


def clips(generator, split):
    """The cached clips of a generator: 400 training sentences, or 200 test ones."""
    n, seed = {"train": (400, 27), "test": (200, 2700)}[split]
    return trained(__file__, "clips", generator, n, seed)


# The training runs
def detector(*generators):
    """The detector trained on the clips of these generators, in eval mode, and its run."""
    run = trained(__file__, "detector", *generators)
    model = Detector()
    model.load_state_dict(run["state"])
    return model.eval(), run


@torch.no_grad()
def scores(model, waves, batch=100):
    return torch.cat([torch.sigmoid(model(waves[i : i + batch]))
                      for i in range(0, len(waves), batch)])


def auc(model, generator, change=None):
    """AUC of real against fake test clips of a generator, after an optional change of both."""
    x, y = labelled([clips(generator, "test")])
    if change is not None:
        x = torch.stack([torch.tensor(change(w.numpy()), dtype=torch.float32) for w in x])
    return float(roc_auc_score(y.numpy(), scores(model, x).numpy()))
