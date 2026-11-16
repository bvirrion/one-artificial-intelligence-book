"""Classifier-free guidance on the given frames: sharper squares, and their drift."""
from lab import longvideo, videogen
from lab.diffusion import guided
from lab.stepruns import trained


def train(name):
    if name == "frames":
        return videogen.train_video("frames")
    return longvideo.train_kind(name)


# The training runs: 4 to 8 min a model on one thread, once, then from the cache.
DATA, _, _ = longvideo.bouncing_squares(64, seed=1, frames=64)  # held-out clips, 64 frames


def report(name, clips):
    print(f"{name:>15}: flicker {longvideo.flicker(clips).nanmean():.3f}, "
          f"speed {longvideo.speed(clips).nanmean():.2f} px a frame, "
          f"{videogen.square_frames(clips).float().mean():4.0%} square frames")


def load(name):
    model = videogen.build("frames") if name == "frames" else longvideo.build(name)
    model.load_state_dict(trained(__file__, name)["state"])
    return model.eval()


def blocks(name, clips):
    """For frames 8-15, 24-31, 40-47 and 56-63: square frames, colour drift, speed."""
    square, drift = videogen.square_frames(clips).float(), longvideo.drift(clips)
    cells = []
    for b in range(8, 64, 16):
        part = clips[:, b:b + 8]
        cells.append(f"{square[:, b:b + 8].mean():4.0%} {drift[:, b:b + 8].nanmean():.2f} "
                     f"{longvideo.speed(part).nanmean():.2f}")
    print(f"{name:>8} | " + " | ".join(cells))


print(f"{'frames':>8} | " + " | ".join(f"{b:>2}-{b + 7:<11}" for b in range(8, 64, 16)))
model = load("extend")
for w in (1, 2, 4):
    blocks(f"w = {w}", longvideo.extend(guided(model, w), DATA[:32, :8], 64))
