"""Exercise 5: the augmented model sampled with its own frames noised to four levels."""
from lab import longvideo, videogen
from lab.stepruns import trained


def train(name):
    if name == "frames":
        return videogen.train_video("frames")
    return longvideo.train_kind(name)


# The training runs: shared with the steps through the cache.
DATA, _, _ = longvideo.bouncing_squares(64, seed=1, frames=64)
model = longvideo.build("extend_noisy")
model.load_state_dict(trained(__file__, "extend_noisy")["state"])
model.eval()
for level in (0.0, 0.1, 0.2, 0.3):
    model.noise_level = level
    clip = longvideo.extend(model, DATA[:32, :8], 64)
    print(f"noise level {level:.1f}: frames 56-63: "
          f"{videogen.square_frames(clip[:, 56:]).float().mean():.0%} square, "
          f"colour drift {longvideo.drift(clip)[:, 56:].nanmean():.2f}")
