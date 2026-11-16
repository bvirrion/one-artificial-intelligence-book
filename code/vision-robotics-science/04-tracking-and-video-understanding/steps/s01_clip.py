"""A clip: three balls moving in straight lines and bouncing off the borders, with the
truth of every frame. Frame 0 printed at half resolution, then the balls' centres around a
crossing."""
from lab.detscenes import make_clip

clip = make_clip(30)
print(f"{clip.frames.shape[0]} frames of {clip.frames.shape[2]} x {clip.frames.shape[3]},"
      f" balls {clip.ids.tolist()}")
red = clip.frames[0, 0] - clip.frames[0, 1] > 0.3                # a ball's pixels
for row in red[::4, ::2]:
    print("".join("#" if v else "." for v in row))
for f in (0, 18, 20, 22, 24, 26):
    pos = " ".join(f"{k}: ({x:4.1f}, {y:4.1f})" for k, (x, y) in enumerate(clip.centres[f]))
    print(f"frame {f:2d}  {pos}  visible {' '.join(f'{v:.2f}' for v in clip.visible[f])}")
