"""Video generation pieces (Book 13, ch. 2): clips that never bounce, a temporal block, a
factorised video denoiser built around Book 12's image U-Net, and the clip test.

Every model is called model(x, t, cond=None) like Book 12's: x is a clip (B, F, C, H, W) in
[-1, 1], t a float tensor (B,) in [0, 1] (t = 0 data, t = 1 noise).
"""
import math

import numpy as np
import torch
from torch import nn

from lab import clips
from lab.attention import MultiHeadAttention
from lab.denoisers import AttnBlock, UNet
from lab.flowmatch import ode_sample
from lab.gentrain import flow_objective, train_steps


def moving_squares(n, seed, frames=8, size=16, radius=(2.0, 2.5), speed=(0.75, 1.0),
                   colours=tuple(clips.COLOURS)):
    """n clips of one square moving in a straight line that never meets a wall.

    Returns (video (n, F, 3, H, W) in [-1, 1], tracks (n, F, 2) centres in pixels). Clip i
    draws its direction, speed and a start from which the whole path stays inside.
    """
    names = list(clips.DIRECTIONS)
    videos, tracks = [], []
    for i in range(n):
        rng = np.random.default_rng([29, seed, i])
        direction = names[rng.integers(len(names))]
        r, s = rng.uniform(*radius), rng.uniform(*speed)
        ux, uy = clips.DIRECTIONS[direction]
        step = np.array([ux, uy]) * s / math.hypot(ux, uy) * (frames - 1)
        lo = r + 1 + np.maximum(0.0, -step)
        hi = size - r - 1 - np.maximum(0.0, step)
        start = tuple(rng.uniform(lo, hi))
        c = clips.make_clip(int(rng.integers(2**31)), frames=frames, size=size, speed=(s, s),
                            radius=(r, r), shapes=("square",), colours=colours,
                            directions=[direction], starts=[start])
        videos.append(c.video)
        tracks.append(c.tracks[0])
    video = torch.from_numpy(np.stack(videos)) * 2 - 1
    return video, torch.from_numpy(np.stack(tracks)).float()


MAX_FRAMES = 64


def frame_position(frames, d):
    """Sinusoidal positions of frames 0..frames-1 -> (frames, d)."""
    pos = torch.arange(frames, dtype=torch.float32)[:, None]
    freqs = torch.exp(-math.log(100.0) * torch.arange(0, d, 2, dtype=torch.float32) / d)
    pe = torch.zeros(frames, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freqs), torch.cos(pos * freqs)
    return pe


class TemporalBlock(nn.Module):
    """Attention across frames: each spatial position is a sequence of F tokens.

    h is (B*F, N, d) tokens or (B*F, d, H, W) feature maps, frame by frame. position adds a
    sinusoidal frame position (up to MAX_FRAMES) to the attention's input; zero_init starts
    the output map at zero, so the block starts as the identity.
    """

    def __init__(self, d, heads, position=True, zero_init=True):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads)
        self.position = position
        self.register_buffer("pos", frame_position(MAX_FRAMES, d), persistent=False)
        if zero_init:
            nn.init.zeros_(self.attn.out.weight)
            nn.init.zeros_(self.attn.out.bias)

    def forward(self, h, frames):
        if h.ndim == 4:  # feature maps: positions become tokens and back
            BF, d, H, W = h.shape
            out = self(h.flatten(2).transpose(1, 2), frames)
            return out.transpose(1, 2).reshape(BF, d, H, W).contiguous()
        BF, N, d = h.shape
        x = h.view(BF // frames, frames, N, d).transpose(1, 2).reshape(-1, frames, d)
        q = self.norm(x) + (self.pos[:frames] if self.position else 0)
        x = x + self.attn(q, q, q)[0]
        return x.view(BF // frames, N, frames, d).transpose(1, 2).reshape(BF, N, d)


def frame_model(in_channels=3, base=16, seed=0):
    """Book 12's U-Net for single 16 x 16 frames: the image model video models are built on."""
    return UNet(in_channels, out_channels=3, base=base, seed=seed)


def attention_sites(image):
    """The U-Net's attention blocks, in the order its forward pass calls them."""
    blocks = [*image.down_attn, image.mid_attn, *image.up_attn]
    return [b for b in blocks if isinstance(b, AttnBlock)]


class FactorisedDenoiser(nn.Module):
    """An image U-Net with one temporal block after each of its attention blocks.

    The U-Net sees the B*F frames one at a time; each temporal block sees each position of
    a feature map as a sequence of F frames. first_frame: the U-Net takes 6 channels, and
    cond is a clean first frame (B, 3, H, W) shown to every frame; zeros mean no condition.
    """

    def __init__(self, image, temporal=True, position=True, zero_init=True, first_frame=False,
                 size=16, seed=1):
        super().__init__()
        self.image, self.first_frame, self.size = image, first_frame, size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.temporal = nn.ModuleList(
                TemporalBlock(b.norm.num_channels, b.attn.heads, position, zero_init)
                for b in attention_sites(image)) if temporal else None

    def null_cond(self, n):
        return torch.zeros(n, 3, self.size, self.size) if self.first_frame else None

    def forward(self, x, t, cond=None):
        B, F = x.shape[:2]
        if self.first_frame:
            cond = self.null_cond(B) if cond is None else cond
            x = torch.cat([x, cond[:, None].expand(-1, F, -1, -1, -1)], dim=2)
        temporal = iter(self.temporal or ())

        def attend(block, h, context):  # the U-Net's own step, then a temporal block
            h = UNet._attend(self.image, block, h, context)
            if isinstance(block, AttnBlock) and self.temporal is not None:
                h = next(temporal)(h, F)
            return h

        self.image._attend = attend
        try:
            out = self.image(x.flatten(0, 1), t.repeat_interleave(F))
        finally:
            del self.image._attend
        return out.view(B, F, *out.shape[1:])


def inflate(image, **kw):
    """A FactorisedDenoiser around a trained image model whose weights are frozen."""
    for p in image.parameters():
        p.requires_grad_(False)
    return FactorisedDenoiser(image, **kw)


KINDS = {  # the chapter's models: what each changes from the plain factorised denoiser
    "frames": {},  # the image model alone, trained on single frames
    "scratch": {},  # image U-Net and temporal blocks, all trained on clips
    "inflated": {"inflate": True},  # temporal blocks only, on the frozen frame model
    "random_init": {"inflate": True, "zero_init": False},
    "no_position": {"inflate": True, "position": False},
    "first_frame": {"first_frame": True},  # conditioned on a clean first frame
}
INFLATED = ("inflated", "random_init", "no_position")


def build(kind, image_state=None):
    """An untrained model of a kind; an inflated kind needs the frame model's weights."""
    opts = KINDS[kind]
    if kind == "frames":
        return frame_model()
    if opts.get("inflate"):
        image = frame_model()
        image.load_state_dict(image_state)
        return inflate(image, zero_init=opts.get("zero_init", True),
                       position=opts.get("position", True))
    first = opts.get("first_frame", False)
    return FactorisedDenoiser(frame_model(6 if first else 3, seed=2), first_frame=first)


def sample(model, n, seed, steps=20, cond=None, frames=8):
    """n clips from model by Book 12's Euler sampler, clamped to [-1, 1]."""
    g = torch.Generator().manual_seed(seed)
    if isinstance(model, UNet):  # a frame model: n * F images
        x = ode_sample(model, (n * frames, 3, 16, 16), g, steps)
        return x.view(n, frames, 3, 16, 16).clamp(-1, 1)
    return ode_sample(model, (n, frames, 3, 16, 16), g, steps, cond=cond).clamp(-1, 1)


def train_video(kind, image_state=None, steps=1500, every=250):
    """Train one kind on moving_squares(2048, 0) by flow matching; every `every` steps (and at
    step 0) sample 32 clips and record the median track error and the share of square frames.
    """
    video, _ = moving_squares(2048, seed=0)
    model = build(kind, image_state)
    first = KINDS[kind].get("first_frame", False)
    held_out, _ = moving_squares(32, seed=1)
    cond = held_out[:, 0] if first else None
    curve = []

    def log(step, loss):
        model.eval()
        clips_ = sample(model, 32, seed=2, cond=cond)
        curve.append([step, float(track_error(clips_).nan_to_num(float("inf")).median()),
                      float(square_frames(clips_).float().mean())])
        model.train()

    log(0, None)
    if kind == "frames":
        data, batch = video.flatten(0, 1), 64
    else:
        data, batch = ((video, video[:, 0]) if first else video), 16
    run = train_steps(model, flow_objective(p_uncond=0.1 if first else 0.0), data, steps,
                      batch=batch, lr=1e-3, warmup=100, log=log, log_every=every)
    return {"state": model.state_dict(), "losses": run["losses"], "curve": curve}


def centres(video, threshold=0.0):
    """The brightness-weighted centre (x, y) of each frame's pixels above threshold.

    video (B, F, C, H, W) in [-1, 1] -> (B, F, 2); a frame with nothing above is nan.
    """
    v = video.amax(dim=2) - threshold
    w = v.clamp(min=0)
    H, W = v.shape[-2:]
    ys, xs = torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32)
    total = w.sum(dim=(-2, -1))
    x = (w * xs).sum(dim=(-2, -1)) / total
    y = (w * ys[:, None]).sum(dim=(-2, -1)) / total
    return torch.stack([x, y], dim=-1)


def track_error(video, threshold=0.0):
    """The clip test: fit one constant velocity to each clip's centres by least squares.

    Returns the root mean square residual per clip, in pixels (B,): 0 for a square moving
    in a straight line at constant speed; nan if a frame is empty.
    """
    p = centres(video, threshold)
    F = p.shape[1]
    f = torch.arange(F, dtype=torch.float32)
    A = torch.stack([torch.ones(F), f], dim=1)
    coef = torch.linalg.pinv(A) @ p  # (B, 2, 2)
    resid = p - A @ coef
    return resid.pow(2).sum(dim=-1).mean(dim=-1).sqrt()


def square_frames(video, threshold=0.0, area=(9, 36)):
    """The per-frame test: is each frame one filled square? video (B, F, C, H, W) -> (B, F) bool.

    The pixels above threshold must fill at least 90 % of their bounding box, and number
    between area[0] and area[1].
    """
    on = video.amax(dim=2) > threshold  # (B, F, H, W)
    count = on.sum(dim=(-2, -1))
    rows, cols = on.any(dim=-1), on.any(dim=-2)
    H, W = on.shape[-2:]
    idx_h, idx_w = torch.arange(H), torch.arange(W)
    height = torch.where(rows, idx_h, -1).amax(-1) - torch.where(rows, idx_h, H).amin(-1) + 1
    width = torch.where(cols, idx_w, -1).amax(-1) - torch.where(cols, idx_w, W).amin(-1) + 1
    box = (height * width).clamp(min=1)
    return (count >= area[0]) & (count <= area[1]) & (count >= 0.9 * box)
