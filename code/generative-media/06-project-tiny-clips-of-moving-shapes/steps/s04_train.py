"""The training run: the autoencoder, a feature network for the distance, then the denoiser."""
import hashlib
import inspect
import sys
import time
from pathlib import Path

import torch
from lab.diffusion import guided
from lab.flowmatch import ode_sample
from lab.gentrain import flow_objective, train_steps
from lab.stepruns import trained
from lab.vae import train_vae
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the cached run starts from the repository root
import s01_spec  # noqa: E402
import s02_data  # noqa: E402
import s03_model  # noqa: E402
from s01_spec import acceptance, read, real_clips  # noqa: E402
from s02_data import SEEN, ids, training_set  # noqa: E402
from s03_model import Captioned, autoencoder  # noqa: E402


def version():
    """The source of all that the runs use from steps 1 to 3: part of every cache key."""
    used = (s01_spec.read, s01_spec.direction, s01_spec.returned, s01_spec.acceptance,
            s01_spec.clean, s01_spec.real_clips, s02_data.ids, s02_data.held_out,
            s02_data.training_set, s03_model.autoencoder, s03_model.CaptionEncoder,
            s03_model.Captioned)
    fixed = (s01_spec.NAMES, s01_spec.STEP, s02_data.WORDS, sorted(s02_data.HELD_OUT), SEEN)
    text = "".join(map(inspect.getsource, used)) + repr(fixed)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def run(name):
    return trained(__file__, name, version())


def train(name, code):
    start, video, captions = time.perf_counter(), *training_set()
    if name == "ae":
        vae = autoencoder()
        out = {"rec": train_vae(vae, Pixels(video), 1500, batch=16, beta=0.0)["rec"]}
        out["state"] = vae.state_dict()
    elif name == "features":
        out = train_features(video)
    else:
        out = train_denoiser(video, captions, shuffle=name == "shuffled")
    return {**out, "seconds": time.perf_counter() - start}


class Pixels:
    """uint8 clips read as float clips in [-1, 1], a batch at a time (0.4 GB, not 1.6)."""

    def __init__(self, video):
        self.video = video

    def __len__(self):
        return len(self.video)

    def __getitem__(self, i):
        return self.video[i].float() / 127.5 - 1


class Features(nn.Module):
    """A clip (B, 16, 3, 32, 32) -> 32 features; its head says what each colour does."""

    def __init__(self, seed=0):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.body = nn.Sequential(
                nn.Conv3d(3, 8, 3, stride=(1, 2, 2), padding=1), nn.ReLU(),  # 16 x 16 x 16
                nn.Conv3d(8, 16, 3, stride=2, padding=1), nn.ReLU(),  # 8 x 8 x 8
                nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 4 x 4 x 4
                nn.Flatten(), nn.Linear(2048, 32), nn.ReLU())
            self.head = nn.Linear(32, 20)

    def forward(self, clip):
        return self.body(clip.transpose(1, 2))


def targets(video):
    """(B, 20): for each colour, whether it is there, where it starts, and its move a frame."""
    rows = []
    for i in range(0, len(video), 256):
        count, centre = read(video[i:i + 256].float() / 255)
        there = (count[:, 0] >= 2).float()[..., None]  # (B, 4, 1)
        move = (centre[:, 3] - centre[:, 0]) / 3
        rows.append(torch.cat([there, centre[:, 0] / 32, move], -1).nan_to_num(0).flatten(1))
    return torch.cat(rows)


def train_features(video):
    y, model = targets(video), Features()

    def draw(n, generator):
        idx = torch.randint(0, len(video), (n,), generator=generator)
        return Pixels(video)[idx], y[idx]

    def loss(m, x, target, generator):
        return (m.head(m(x)) - target).pow(2).mean()

    r = train_steps(model, loss, draw, 2000, batch=32, lr=1e-3, warmup=100)
    return {"state": model.state_dict(), "losses": r["losses"]}


def latents(vae, video):
    with torch.no_grad():
        return torch.cat([vae.encode(Pixels(video)[i:i + 256])[0]
                          for i in range(0, len(video), 256)])


@torch.no_grad()
def generate(vae, model, scale, captions, weight=3.0, seed=0, steps=20):
    """uint8 clips for the captions: guided flow sampling in the latent, then the decoder."""
    out = []
    for i in range(0, len(captions), 128):
        cond = ids(captions[i:i + 128])
        g = torch.Generator().manual_seed(seed + i)
        z = ode_sample(guided(model, weight), (len(cond), 8, 4, 8, 8), g, steps, cond=cond)
        out.append(((vae.decode(z / scale).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8))
    return torch.cat(out)


def pairs(size, n, generator, shuffle=False):
    """A batch: which clips, and whose captions go with them (the same, unless shuffled)."""
    idx = torch.randint(0, size, (n,), generator=generator)
    return idx, idx[torch.randperm(n, generator=generator)] if shuffle else idx


def train_denoiser(video, captions, shuffle, steps=10000):
    vae = autoencoder()
    vae.load_state_dict(run("ae")["state"])
    z = latents(vae.eval(), video)
    scale, words, check, curve = float(1 / z.std()), ids(captions), SEEN * 8, []
    z = z * scale

    def draw(n, generator):
        idx, given = pairs(len(z), n, generator, shuffle)
        return z[idx], words[given]

    def log(step, loss):
        a = acceptance(generate(vae, model, scale, check), check)
        keys = ("agreement", "track", "flicker", "returns")
        curve.append([step, loss, *(a[k] for k in keys)])

    model = Captioned()
    objective = flow_objective(p_uncond=0.1, t_dist="logit_normal")
    r = train_steps(model, objective, draw, steps, batch=32, lr=1e-3, warmup=200,
                    ema_decay=0.999, log=log, log_every=1000)
    return {"state": r["ema"].state_dict(), "losses": r["losses"], "curve": curve,
            "scale": scale}


# The training runs: about 12, 3 and 62 minutes on one thread, once, then from the cache.
def load(name="model"):
    """The trained autoencoder, a denoiser ("model" or "shuffled") and its latent scale."""
    vae, model, result = autoencoder(), Captioned(), run(name)
    vae.load_state_dict(run("ae")["state"])
    model.load_state_dict(result["state"])
    return vae.eval(), model.eval(), result["scale"]


if __name__ == "__main__":
    test, words = real_clips(256, seed=99)
    vae = load()[0]
    with torch.no_grad():
        back = vae.decode(vae.encode(Pixels(test)[:])[0]).clamp(-1, 1)
    a = acceptance((back + 1) / 2, words)
    print("autoencoder alone, 256 test clips:", " ".join(f"{k} {v:.3f}" for k, v in a.items()))
    result = run("model")
    print(f"denoiser: {len(result['losses'])} steps, loss {result['losses'][0]:.3f} at the "
          f"first, {sum(result['losses'][-500:]) / 500:.3f} over the last 500")
    print(" step   loss  agreement  track  flicker  returns")
    for step, loss, *a in result["curve"]:
        print(f"{step:5d}  {loss:.3f}  {a[0]:9.3f}  {a[1]:5.2f}  {a[2]:7.3f}  {a[3]:7.2f}")
    print({k: f"{run(k)['seconds'] / 60:.0f} min" for k in ("ae", "features", "model")})
