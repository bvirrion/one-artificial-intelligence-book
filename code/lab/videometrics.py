"""Measuring video models (Book 13, ch. 5): two feature networks, one that sees a frame and one
that sees a clip, the Frechet distances over their features, a motion statistic from optical
flow, a temporal consistency score, and a rater that compares two clips by rules.

Clips are (B, F, 3, H, W) in [-1, 1], as in lab.videogen. The feature networks are trained on
lab.videogen.moving_squares to predict what a frame or a clip shows: our stand-ins for the
image and video classifiers whose features published metrics use.
"""
import numpy as np
import torch
from scipy import ndimage
from torch import nn

from lab import genmetrics, spacetime, videogen
from lab.flowmatch import ode_sample
from lab.gentrain import train_steps

D = 32  # features per frame or per clip
GENERATORS = ("real", "frozen", "per-frame", "video", "latent")


@torch.no_grad()
def generate(name, load, n=2048, seed=5, chunk=256):
    """n clips (float16) of a generator. "real", and "frozen" (frame 0 of each real clip, 8
    times), from moving_squares(n, seed=2); "per-frame" and "video", chapter 2's frame model
    and video model; "latent", chapter 3's latent model and its autoencoder.
    load(chapter, name) returns that chapter's cached training result."""
    if name in ("real", "frozen"):
        video, _ = videogen.moving_squares(n, seed=2)
        return (video if name == "real" else video[:, :1].expand_as(video).clone()).half()
    if name == "latent":
        run = load(3, "latent_ae")
        model, vae = spacetime.latent_denoiser(), spacetime.video_vae("ae2")
        model.load_state_dict(run["state"])
        vae.load_state_dict(load(3, "ae2")["state"])

        def draw(k, s):
            z = ode_sample(model.eval(), (k, 4, 4, 4, 4), torch.Generator().manual_seed(s), 20)
            return vae.eval().decode(z / run["scale"]).clamp(-1, 1)
    else:
        kind = "frames" if name == "per-frame" else "scratch"
        model = videogen.build(kind)
        model.load_state_dict(load(2, kind)["state"])

        def draw(k, s):
            return videogen.sample(model.eval(), k, seed=s)
    return torch.cat([draw(chunk, seed + i) for i in range(0, n, chunk)])[:n].half()


def frame_targets(video, tracks):
    """What a frame shows (B, F, 6): the square's centre and side over 16, and its colour."""
    on = (video.amax(dim=2) > 0).float()  # (B, F, H, W)
    colour = (video * on[:, :, None]).sum(dim=(-2, -1)) / on.sum(dim=(-2, -1))[..., None]
    side = on.sum(dim=(-2, -1)).sqrt()[..., None]
    return torch.cat([tracks / 16, side / 16, colour], dim=-1)


def clip_targets(video, tracks):
    """What a clip shows (B, 8): where it starts, its velocity in pixels a frame, its side and
    colour (from frame 0)."""
    f = frame_targets(video, tracks)[:, 0]
    velocity = (tracks[:, -1] - tracks[:, 0]) / (tracks.shape[1] - 1)
    return torch.cat([f[:, :2], velocity, f[:, 2:]], dim=-1)


class FrameEncoder(nn.Module):
    """A frame (B, 3, 16, 16) -> features (B, D); head(features) predicts frame_targets."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.body = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 8 x 8
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # 4 x 4
            nn.Flatten(), nn.Linear(512, D), nn.ReLU())
        self.head = nn.Linear(D, 6)

    def forward(self, x):
        return self.body(x)


class ClipEncoder(nn.Module):
    """A clip (B, 8, 3, 16, 16) -> features (B, D); head(features) predicts clip_targets."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.body = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 4 x 8 x 8
            nn.Conv3d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # 2 x 4 x 4
            nn.Flatten(), nn.Linear(1024, D), nn.ReLU())
        self.head = nn.Linear(D, 8)

    def forward(self, clip):
        return self.body(clip.transpose(1, 2))  # Conv3d wants (B, C, F, H, W)


def train_encoder(kind, steps=2000, seed=0):
    """Train a FrameEncoder ("frame") or ClipEncoder ("clip") on 2,048 training clips to
    predict what they show; returns {"state", "losses"}."""
    video, tracks = videogen.moving_squares(2048, seed=0)
    if kind == "frame":
        x, y = video.flatten(0, 1), frame_targets(video, tracks).flatten(0, 1)
        model = FrameEncoder(seed)
    else:
        model, x, y = ClipEncoder(seed), video, clip_targets(video, tracks)

    def loss(m, inputs, targets, generator):
        return (m.head(m(inputs)) - targets).pow(2).mean()

    run = train_steps(model, loss, (x, y), steps, batch=64, lr=1e-3, warmup=100)
    return {"state": model.state_dict(), "losses": run["losses"]}


@torch.no_grad()
def features(encoder, video, batch=256):
    """Frame encoder: (B * F, D), every frame of every clip; clip encoder: (B, D)."""
    x = video.flatten(0, 1) if isinstance(encoder, FrameEncoder) else video
    return torch.cat([encoder(x[i:i + batch].float()) for i in range(0, len(x), batch)])


def frechet(encoder, real, fake):
    """The Frechet distance between the Gaussians fitted to real's and fake's features."""
    return genmetrics.fid_from_features(features(encoder, real), features(encoder, fake))


def flow_speeds(video, window=5, blur=1.0):
    """Lucas-Kanade flow between consecutive frames (chapter 1), averaged over the pixels whose
    window has texture in two directions: the speed in pixels a frame, one per frame pair."""
    out = []
    for clip in video.float().numpy():
        grey = [ndimage.gaussian_filter(f.mean(axis=0).astype(np.float64), blur) for f in clip]
        for a, b in zip(grey[:-1], grey[1:], strict=True):
            iy, ix = np.gradient((a + b) / 2)
            it = b - a
            s = [ndimage.uniform_filter(f, window)
                 for f in (ix * ix, ix * iy, iy * iy, ix * it, iy * it)]
            det = s[0] * s[2] - s[1] ** 2
            seen = det > 0.05 * det.max() if det.max() > 0 else det > 1
            u = (-s[2] * s[3] + s[1] * s[4])[seen] / det[seen]
            v = (s[1] * s[3] - s[0] * s[4])[seen] / det[seen]
            out.append(float(np.hypot(u.mean(), v.mean())) if seen.any() else 0.0)
    return torch.tensor(out)


def motion_distance(real, fake):
    """The 1-Wasserstein distance between the flow speeds of two sets of clips, in pixels."""
    a, b = flow_speeds(real).sort().values, flow_speeds(fake).sort().values
    q = torch.linspace(0, 1, 101)
    return float((a.quantile(q) - b.quantile(q)).abs().mean())


def consistency(encoder, video):
    """Temporal consistency score: the mean cosine similarity of the frame features of
    consecutive frames (1 for a clip whose frames are all the same)."""
    f = features(encoder, video).view(len(video), video.shape[1], -1)
    return float(nn.functional.cosine_similarity(f[:, 1:], f[:, :-1], dim=-1).mean())


def moves_well(video, speed=(0.5, 1.5), straight=0.5):
    """(B,) True where a clip's square moves at a plausible speed, in pixels a frame, along a
    nearly straight path: its track error is below `straight` pixels."""
    p = videogen.centres(video)
    v = (p[:, 1:] - p[:, :-1]).norm(dim=-1).mean(dim=1)
    err = videogen.track_error(video)
    return (v >= speed[0]) & (v <= speed[1]) & (err < straight)


def rate(a, b, rule):
    """A rater's vote between clips a and b (B each): 1.0 where it prefers a, 0.5 for a tie.
    "motion" prefers the clip that moves well; "sharp" the clip with more square frames."""
    if rule == "motion":
        sa, sb = moves_well(a).float(), moves_well(b).float()
    else:
        sa, sb = (videogen.square_frames(v).float().mean(dim=1) for v in (a, b))
    return (sa > sb).float() + 0.5 * (sa == sb).float()
