"""Object permanence: a square passes behind a bar; does the extended clip bring it back?"""
from lab import longvideo, videogen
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


def returns(name, make):
    """make(start (n, 8, ...)) -> a 40-frame clip; the share of squares back, by bar width."""
    cells = []
    for width in (4, 6, 8):
        clips, tracks, visible = longvideo.occluded(width)
        back, hidden = longvideo.reappears(visible, given=8)
        made = clips if make is None else make(clips[:, :8])
        rate = longvideo.came_back(made, tracks, back).mean()
        cells.append(f"{hidden} hidden: {rate:4.0%}")
    print(f"{name:>10}: " + ", ".join(cells))


returns("data", None)
returns("context 4", lambda start: longvideo.extend(load("extend"), start, 40))
