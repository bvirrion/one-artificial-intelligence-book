"""A small WaveNet: dilated causal convolutions over mu-law classes, conditioned on log-mel."""
import hashlib
import inspect
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import vocoder
from lab.stepruns import trained
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
import s03_mulaw  # noqa: E402
from s03_mulaw import mulaw_encode  # noqa: E402

LAYERS, RES, SKIP, CLASSES = 10, 32, 64, 256
FIELD = 2 ** LAYERS  # 1,024 samples


class WaveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(CLASSES, RES)  # the previous sample, as a class
        self.cond = nn.Conv1d(vocoder.N_MELS, 2 * RES * LAYERS, 1)  # mel, every layer's gates
        self.dilated = nn.ModuleList(nn.Conv1d(RES, 2 * RES, 2, dilation=2 ** i)
                                     for i in range(LAYERS))
        self.res = nn.ModuleList(nn.Conv1d(RES, RES, 1) for _ in range(LAYERS))
        self.skip = nn.ModuleList(nn.Conv1d(RES, SKIP, 1) for _ in range(LAYERS))
        self.out = nn.Sequential(nn.ReLU(), nn.Conv1d(SKIP, SKIP, 1), nn.ReLU(),
                                 nn.Conv1d(SKIP, CLASSES, 1))

    def forward(self, previous, mel_per_sample):
        """previous: (B, T) classes of samples t - 1; mel (B, N_MELS, T). Logits (B, 256, T)"""
        h = self.embed(previous).transpose(1, 2)
        conds = self.cond(mel_per_sample).chunk(LAYERS, dim=1)
        skips = 0
        for i, conv in enumerate(self.dilated):
            z = conv(F.pad(h, (2 ** i, 0))) + conds[i]  # pad on the left only: causal
            a, b = z.chunk(2, dim=1)
            g = torch.tanh(a) * torch.sigmoid(b)  # the gated unit
            skips = skips + self.skip[i](g)
            h = h + self.res[i](g)
        return self.out(skips)


def per_sample(mel, start, length):
    """The frame of each sample: sample n belongs to the frame centred nearest to it."""
    idx = (torch.arange(start, start + length) + vocoder.HOP // 2) // vocoder.HOP
    return mel[:, idx.clamp(max=mel.shape[1] - 1)]


def train(name, steps, version):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    waves, mels = vocoder.training_set()
    model, log = WaveNet(), []
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    span = 4000 + FIELD  # 4,000 samples scored, each with its full field of past samples
    for _step in range(steps):
        prev, target, cond = [], [], []
        for _ in range(4):
            i = int(torch.randint(len(waves), (1,), generator=gen))
            t = int(torch.randint(len(waves[i]) - span - 1, (1,), generator=gen))
            q = torch.tensor(mulaw_encode(waves[i][t:t + span + 1].numpy()))
            prev.append(q[:-1])
            target.append(q[1:])
            cond.append(per_sample(mels[i], t + 1, span))
        logits = model(torch.stack(prev), torch.stack(cond))
        loss = F.cross_entropy(logits[:, :, FIELD:], torch.stack(target)[:, FIELD:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append(float(loss.detach()))
    return {"state": model.state_dict(), "log": log}


# The training runs: about 2,000 steps, once, then from the cache.
def load(steps=2000):
    version = hashlib.sha256(inspect.getsource(s03_mulaw).encode()).hexdigest()[:12]
    run = trained(__file__, "wavenet", steps, version)
    model = WaveNet()
    model.load_state_dict(run["state"])
    return model.eval(), run["log"]


if __name__ == "__main__":
    model, log = load()
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters; field {FIELD} samples")
    for step in (1, 100, 500, 1000, 2000):
        window = log[max(0, step - 50):step]
        print(f"step {step:5d}: cross-entropy {sum(window) / len(window):.3f} nats")
    print(f"uniform over 256 classes: {torch.log(torch.tensor(256.0)):.3f} nats")
