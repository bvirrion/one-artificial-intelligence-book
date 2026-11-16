"""Exercise 2: changed pixels of a square of side 8 moving 2 pixels a frame."""
from _steps import load
from lab.clips import make_clip

changed = load("s03_shuffle").changed
for x0 in (6.0, 6.5, 6.3):
    clip = make_clip(0, frames=6, shapes=("square",), radius=(4.0, 4.0), speed=(2.0, 2.0),
                     directions=("right",), starts=((x0, 16.0),))
    share = changed(clip.video)
    print(f"start x {x0}: side {clip.masks[0, 0].sum(axis=0).max()} px, changed pixels per frame",
          [round(s * 1024) for s in share])
