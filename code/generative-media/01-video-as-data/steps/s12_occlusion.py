"""A disc passes behind a bar: the pixels lose it, the true track does not."""
import numpy as np
from lab.clips import COLOURS, make_clip

clip = make_clip(1, frames=16, size=32, objects=1, speed=(1.25, 1.25), shapes=("disc",),
                 radius=(3.0, 3.0), occluder=True, directions=("right",),
                 starts=((4.0, 16.0),))
shape, colour, _ = clip.shapes[0]
target = np.array(COLOURS[colour], dtype=np.float32)[:, None, None]
bar = np.nonzero(np.all(np.isclose(clip.video[0], 0.5), axis=(0, 1)))[0]  # grey in every row
print(f"caption: {clip.caption}; the bar covers columns {bar[0]} to {bar[-1]}")
print("frame  true x  visible pixels  tracked x")
for f, frame in enumerate(clip.video):
    visible = np.all(np.isclose(frame, target), axis=0)  # pixels of the disc's colour
    cols = np.nonzero(visible)[1]
    tracked = f"{cols.mean() + 0.5:6.2f}" if len(cols) else "     -"
    print(f"{f:5d}  {clip.tracks[0, f, 0]:6.2f}  {visible.sum():14d}  {tracked}")
