"""The acceptance test, written before any model: a program reads every clip back."""
import numpy as np
import torch
from lab import clips

NAMES = ("red", "green", "blue", "yellow")
PALETTE = torch.tensor([clips.COLOURS[c] for c in NAMES])  # (4, 3)
STEP = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
# Each measure's band; the distance is in units of the distance between two real sets.
BANDS = {"agreement": (0.80, 1.0), "track": (0.0, 0.50), "flicker": (0.0, 0.02),
         "returns": (0.80, 1.0), "distance": (0.0, 10.0)}


def parse(caption):
    """'red square right, blue disc up' -> [('red', 'square', 'right'), ('blue', ...)]."""
    return [tuple(part.split()) for part in caption.split(", ")]


def read(video):
    """Clips (B, F, 3, H, W) in [0, 1] -> pixel counts (B, F, 4) and centres (B, F, 4, 2)
    of the four colours; a centre is nan where the colour has fewer than 2 pixels."""
    near = (video[:, :, None] - PALETTE[:, :, None, None]).norm(dim=3) < 0.3  # (B, F, 4, H, W)
    count = near.sum(dim=(-2, -1)).float()
    ys, xs = torch.meshgrid(torch.arange(32.0) + 0.5, torch.arange(32.0) + 0.5, indexing="ij")
    x = (near * xs).sum(dim=(-2, -1)) / count
    y = (near * ys).sum(dim=(-2, -1)) / count
    centre = torch.stack([x, y], dim=-1)
    return count, centre.masked_fill((count < 2)[..., None], float("nan"))


def direction(centre):
    """The direction an object starts in: its move over the first 3 frames it is seen."""
    seen = centre[:, 0].isfinite().nonzero().flatten()
    if len(seen) < 4:
        return None
    move = centre[seen[3]] - centre[seen[0]]
    return max(STEP, key=lambda d: float(move @ torch.tensor(STEP[d], dtype=torch.float)))


def returned(count, centre, bar):
    """None if the object never vanishes next to the bar before the last 3 frames, else
    whether it is seen again. count (F,), centre (F, 2), bar the x of the bar's middle."""
    seen = count >= 2
    for f in range(1, len(seen) - 3):
        if seen[f - 1] and not seen[f] and abs(float(centre[f - 1, 0]) - bar) < 4:
            return bool(seen[f:].any())
    return None


def acceptance(video, captions):
    """Four of the five measures; the distance needs a feature network (step 5)."""
    video = video.float() / 255 if video.dtype == torch.uint8 else video
    count, centre = read(video)
    agree, jerks, back = [], [], []
    for b, caption in enumerate(captions):
        grey = ((video[b] - 0.5).abs() < 0.1).all(dim=1).float().mean(dim=(0, 1)) > 0.8
        bar = float(grey.nonzero().float().mean()) + 0.5
        ok = True
        for colour, _, heading in parse(caption):
            k = NAMES.index(colour)
            c = centre[b, :, k]
            ok = ok and direction(c) == heading
            jerk = (c[2:] - 2 * c[1:-1] + c[:-2]).norm(dim=-1)
            jerks.append(jerk[jerk.isfinite()])
            back.append(returned(count[b, :, k], c, bar))
        agree.append(ok)
    dark = video.amax(dim=2) < 0.2  # (B, F, H, W): background pixels
    both = dark[:, 1:] & dark[:, :-1]
    change = (video[:, 1:] - video[:, :-1]).abs().mean(dim=2)
    kept = [r for r in back if r is not None]
    return {"agreement": sum(agree) / len(agree), "track": float(torch.cat(jerks).median()),
            "flicker": float(change[both].mean()), "returns": sum(kept) / max(len(kept), 1)}


def verdict(name, value):
    low, high = BANDS[name]
    return f"{name:>9}: {value:6.3f}  band {low:.2f} to {high:.2f}  " + \
        ("pass" if low <= value <= high else "FAIL")


def clean(c):
    """Whether every object of a clip shows at least 4 pixels, apart from the other, in its
    first 4 frames, and does not bounce in them: so its caption can be read from the clip."""
    bar = (abs(c.video[0] - 0.5) < 0.01).all(axis=(0, 1))  # (W,) columns of the bar
    seen = c.masks[:, :4] & ~bar  # (objects, 4, H, W)
    apart = not (c.masks[0, :4] & c.masks[1, :4]).any()
    turns = (np.diff(np.sign(np.diff(c.tracks[:, :4], axis=1)), axis=1) != 0).any()
    return bool(seen.sum(axis=(-2, -1)).min() >= 4 and apart and not turns)


def real_clips(n, seed):
    """n clean clips of two shapes of different colours and a bar, and their captions."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        heads = [str(h) for h in rng.choice(list(STEP), 2)]
        c = clips.make_clip(int(rng.integers(2**31)), objects=2, occluder=True,
                            radius=(2.5, 3.5), speed=(0.75, 1.25), shapes=("square", "disc"),
                            colours=NAMES, directions=heads)
        if c.shapes[0][1] != c.shapes[1][1] and clean(c):
            out.append(((c.video * 255).round().astype(np.uint8), c.shapes))
    words = [", ".join(f"{colour} {shape} {head}" for shape, colour, head in s)
             for _, s in out]
    return torch.from_numpy(np.stack([v for v, _ in out])), words  # uint8: 49 kB a clip


if __name__ == "__main__":
    video, captions = real_clips(256, seed=99)  # training uses seeds 0 to 12
    print(len(captions), "real clips;", captions[0])
    for name, value in acceptance(video, captions).items():
        print(verdict(name, value))
