"""Long clips (Book 13, ch. 4): squares that bounce off the walls and may pass behind a bar, a
video denoiser that completes a window from some of its frames, and two ways of making a long
clip from it: window after window, or keyframes first and the frames between them after.

Clips are (B, F, 3, H, W) in [-1, 1]. Models are called model(x, t, cond) like Book 12's, with
cond (B, F, 4, H, W): the given frames (zeros where a frame is not given) and a fourth channel
that is 1 on given frames and 0 elsewhere.
"""
import numpy as np
import torch
from torch import nn

from lab import clips, videogen
from lab.flowmatch import ode_sample
from lab.gentrain import flow_objective, train_steps

WINDOW = 8  # frames the denoiser sees at once
GREY = 0.5  # the bar's colour in [0, 1]


def bouncing_squares(n, seed, frames=64, size=16, radius=(2.0, 2.5), speed=(0.4, 0.6),
                     bar=None, directions=None, starts=None):
    """n clips of one square bouncing off the walls; bar=(left, width) draws a grey vertical
    bar in front of it; directions and starts (one each) as in lab.clips. Returns (video (n,
    F, 3, H, W) in [-1, 1], tracks (n, F, 2) centres in pixels, visible (n, F) the share of
    the square not hidden by the bar)."""
    videos, tracks, visible = [], [], []
    for i in range(n):
        s = int(np.random.default_rng([37, seed, i]).integers(2**31))
        c = clips.make_clip(s, frames=frames, size=size, radius=radius, speed=speed,
                            shapes=("square",), directions=directions, starts=starts)
        video, mask = c.video, c.masks[0]
        seen = np.ones(frames)
        if bar is not None:
            left, width = bar
            video[:, :, :, left:left + width] = GREY
            hidden = mask[:, :, left:left + width].sum(axis=(1, 2))
            seen = 1 - hidden / np.maximum(mask.sum(axis=(1, 2)), 1)
        videos.append(video)
        tracks.append(c.tracks[0])
        visible.append(seen)
    video = torch.from_numpy(np.stack(videos)) * 2 - 1
    return (video, torch.from_numpy(np.stack(tracks)).float(),
            torch.from_numpy(np.stack(visible)).float())


def condition(frames, known):
    """cond for a window: frames (B, F, 3, H, W) shown where known (B, F) is True."""
    k = known[:, :, None, None, None].float().expand(-1, -1, 1, *frames.shape[-2:])
    return torch.cat([frames * k, k], dim=2)


class ContextDenoiser(nn.Module):
    """Chapter 2's factorised U-Net denoiser with 7 input channels: the noisy window and cond.

    context_noise > 0: during training, the given frames are noised to a random level of the
    flow path, up to context_noise, drawn per clip (noise augmentation). At sampling time
    noise_level noises them to one fixed level.
    """

    def __init__(self, context_noise=0.0, noise_level=0.0, seed=2):
        super().__init__()
        self.inner = videogen.FactorisedDenoiser(videogen.frame_model(7, seed=seed))
        self.context_noise, self.noise_level = context_noise, noise_level
        self.generator = torch.Generator().manual_seed(seed)

    def null_cond(self, n, size=16):
        return torch.zeros(n, WINDOW, 4, size, size)  # no frame given

    def forward(self, x, t, cond):
        given, known = cond[:, :, :3], cond[:, :, 3:]
        level = self.noise_level
        if self.training and self.context_noise > 0:
            level = self.context_noise * torch.rand(len(x), generator=self.generator)
        if torch.is_tensor(level) or level > 0:
            s = torch.as_tensor(level, dtype=x.dtype).reshape(-1, 1, 1, 1, 1)
            noise = torch.randn(given.shape, generator=self.generator)
            given = ((1 - s) * given + s * noise) * known
        return self.inner(torch.cat([x, given, known], dim=2), t)


# The chapter's models: the frames each is trained on, which frames of a window are given, and
# the noise on the given frames during training. stride 7: windows of every 7th frame.
KINDS = {
    "extend": {"stride": 1, "given": (4,)},  # the first 4 frames given, the next 4 made
    "extend_noisy": {"stride": 1, "given": (4,), "context_noise": 0.3},
    "extend_long": {"stride": 1, "given": (6,)},  # 6 frames of context, 2 made
    "keyframes": {"stride": 7, "given": (2, 4)},  # every 7th frame, the first 2 or 4 given
    "infill": {"stride": 1, "given": "ends"},  # frames 0 and 7 given, 1 to 6 made
}


def known_pattern(given, n, generator):
    """(n, WINDOW) bool: which frames of each training window are given."""
    known = torch.zeros(n, WINDOW, dtype=torch.bool)
    if given == "ends":
        known[:, [0, WINDOW - 1]] = True
        return known
    counts = torch.tensor(given)[torch.randint(len(given), (n,), generator=generator)]
    return torch.arange(WINDOW)[None] < counts[:, None]


def training_windows(kind, n=4096, seed=0):
    """n training windows of one kind and their cond, from clips with and without a bar."""
    opts = KINDS[kind]
    span = (WINDOW - 1) * opts["stride"] + 1
    plain, _, _ = bouncing_squares(n // 2, seed, frames=span)
    left = np.random.default_rng([41, seed]).integers(3, 8, n - n // 2)
    width = np.random.default_rng([43, seed]).integers(4, 9, n - n // 2)
    barred = [bouncing_squares(1, seed + 1000 + i, frames=span, bar=(int(a), int(w)))[0]
              for i, (a, w) in enumerate(zip(left, width, strict=True))]
    video = torch.cat([plain, *barred])[:, ::opts["stride"]]
    known = known_pattern(opts["given"], len(video), torch.Generator().manual_seed(seed))
    return video, condition(video, known)


def build(kind):
    return ContextDenoiser(context_noise=KINDS[kind].get("context_noise", 0.0))


def train_kind(kind, steps=2000):
    """Flow matching on 4,096 windows, batch 16, with no frame given to 1 window in 10 (for
    classifier-free guidance); returns {"state", "losses"}."""
    model = build(kind)
    video, cond = training_windows(kind)
    run = train_steps(model, flow_objective(p_uncond=0.1), (video, cond), steps, batch=16,
                      lr=1e-3, warmup=100)
    return {"state": model.state_dict(), "losses": run["losses"]}


def complete(model, frames, known, seed, steps=20):
    """Sample a window (B, WINDOW, 3, H, W) given some of its frames, which are kept."""
    cond = condition(frames, known)
    generator = torch.Generator().manual_seed(seed)
    out = ode_sample(model, frames.shape, generator, steps, cond=cond)
    k = known[:, :, None, None, None]
    return torch.where(k, frames, out.clamp(-1, 1))


def extend(model, start, total, context=4, seed=0):
    """A clip of total frames: start (B, s, ...) given, then windows whose first `context`
    frames are the last ones made, each adding WINDOW - context new frames."""
    clip = start
    i = 0
    while clip.shape[1] < total:
        frames = torch.zeros(len(clip), WINDOW, *clip.shape[2:])
        frames[:, :context] = clip[:, -context:]
        known = (torch.arange(WINDOW) < context)[None].expand(len(clip), -1)
        window = complete(model, frames, known, seed + i)
        clip = torch.cat([clip, window[:, context:]], dim=1)
        i += 1
    return clip[:, :total]


def keyframes_first(key_model, fill_model, start, total, stride=7, seed=0):
    """Every stride-th frame first, by extension at the keyframe level from start's frames 0
    and stride; then the frames between each pair of keyframes, with both ends given."""
    keys = extend(key_model, start[:, ::stride][:, :2], -(-total // stride) + 1, context=2,
                  seed=seed)
    clip = [keys[:, :1]]
    for j in range(keys.shape[1] - 1):
        frames = torch.zeros(len(keys), WINDOW, *keys.shape[2:])
        frames[:, 0], frames[:, -1] = keys[:, j], keys[:, j + 1]
        known = torch.zeros(len(keys), WINDOW, dtype=torch.bool)
        known[:, [0, -1]] = True
        clip.append(complete(fill_model, frames, known, seed + 1000 + j)[:, 1:])
    return torch.cat(clip, dim=1)[:, :total]


def object_colour(video, threshold=0.15):
    """The mean colour (B, F, 3) of the pixels whose brightest channel is above threshold: the
    square, not the black background or the grey bar; nan where a frame has none."""
    on = (video.amax(dim=2, keepdim=True) > threshold).float()
    return (video * on).sum(dim=(-2, -1)) / on.sum(dim=(-2, -1))


def flicker(video):
    """Mean change of the square's colour from one frame to the next, over frames where it is
    seen in both (B,): 0 for the data, whose squares never change colour."""
    c = object_colour(video)
    step = (c[:, 1:] - c[:, :-1]).abs().mean(dim=-1)
    return step.nanmean(dim=1)


def drift(video):
    """The square's colour change from the first frame, per frame (B, F)."""
    c = object_colour(video)
    return (c - c[:, :1]).abs().mean(dim=-1)


def speed(video):
    """The mean distance the centre moves per frame (B,), in pixels; chapter 2's centres."""
    p = videogen.centres(video)
    return (p[:, 1:] - p[:, :-1]).norm(dim=-1).nanmean(dim=1)


def occluded(width, n=32, left=4, frames=40):
    """n clips of a square of side 4 moving right at 0.5 px a frame from the left wall,
    behind a bar from x = left of this width, in rows 3 to 13. Returns (video, tracks,
    visible)."""
    parts = [bouncing_squares(1, seed=i, frames=frames, radius=(2.0, 2.0), speed=(0.5, 0.5),
                              bar=(left, width), directions=["right"],
                              starts=[(2.0, 3.0 + 10 * i / n)]) for i in range(n)]
    return tuple(torch.cat([p[k] for p in parts]) for k in range(3))


def reappears(visible, given):
    """The first frame after `given` at which the square, fully hidden before it, is whole
    again (from clip 0, the same for all clips of `occluded`), and the frames it was hidden."""
    first = given + int(torch.nonzero(visible[0, given:] == 0).flatten()[0])
    back = first + int(torch.nonzero(visible[0, first:] == 1).flatten()[0])
    return back, int((visible[0, first:back] == 0).sum())


def object_centre(frame, threshold=0.15):
    """The centre (x, y) of a frame's bright pixels (3, H, W), pixel i spanning [i, i + 1) as
    in the tracks; None if it has none."""
    on = (frame.amax(dim=0) > threshold).float()
    if on.sum() == 0:
        return None
    ys, xs = torch.meshgrid(torch.arange(frame.shape[-2]), torch.arange(frame.shape[-1]),
                            indexing="ij")
    return torch.stack([(xs * on).sum(), (ys * on).sum()]) / on.sum() + 0.5


def came_back(video, tracks, frame, tol=1.5):
    """(B,) 1.0 where the clip shows a square within tol px of the true centre at `frame`."""
    out = torch.zeros(len(video))
    for b in range(len(video)):
        c = object_centre(video[b, frame])
        out[b] = float(c is not None and (c - tracks[b, frame]).norm() < tol)
    return out
