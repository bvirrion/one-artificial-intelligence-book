"""Flicker: how much what should stay the same changes from one frame to the next."""
from lab import longvideo

DATA, _, _ = longvideo.bouncing_squares(64, seed=1, frames=64)  # held-out clips, 64 frames
colour = longvideo.object_colour(DATA[:1, :4])[0]
print("clip 0, colour of the square in frames 0 to 3:")
print(" ".join("(" + ",".join(f"{v:+.2f}" for v in c) + ")" for c in colour.tolist()))
dimmed = DATA.clone()
dimmed[:, 1::2] = (dimmed[:, 1::2] + 1) * 0.8 - 1  # every other frame 20 % darker
for name, clips in (("data", DATA), ("every other frame dimmed", dimmed)):
    print(f"{name:>24}: flicker {longvideo.flicker(clips).mean():.3f}, "
          f"speed {longvideo.speed(clips).mean():.2f} px a frame")
