"""What each scheme costs: model calls and seconds for 64 frames of 8 clips."""
import time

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


schemes = {"context 4": lambda s: longvideo.extend(load("extend"), s, 64),
           "context 6": lambda s: longvideo.extend(load("extend_long"), s, 64, context=6),
           "keyframes": lambda s: longvideo.keyframes_first(load("keyframes"), load("infill"),
                                                            s, 64)}
windows = {"context 4": 14, "context 6": 28, "keyframes": 2 + 10}  # 8 given, 56 made
for name, make in schemes.items():
    start = time.perf_counter()
    make(DATA[:8, :8])
    seconds = time.perf_counter() - start
    calls = windows[name] * 20
    print(f"{name:>10}: {windows[name]:>2} windows, {calls} model calls on 8-frame windows, "
          f"{seconds:5.1f} s, {seconds / 56:.3f} s a made frame")
