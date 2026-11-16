"""Exercise 4: motion-compensated error of a fast disc for search ranges 1, 2, 3."""
import numpy as np
from _steps import load
from lab.clips import make_clip

m = load("s06_compensate")
clip = make_clip(5, frames=32, objects=1, speed=(2.5, 2.5), shapes=("disc",), radius=(5.0, 5.0))
video = clip.video
print("caption:", clip.caption)
for R in (1, 2, 3):
    m.R = R
    m.SHIFTS = sorted(((dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1)),
                      key=lambda s: abs(s[0]) + abs(s[1]))
    err = [np.abs(video[t] - m.compensate(video[t - 1], m.block_match(video[t - 1], video[t]))).mean()
           for t in range(1, len(video))]
    copy = np.mean([np.abs(video[t] - video[t - 1]).mean() for t in range(1, len(video))])
    print(f"R = {R}: motion-compensated {np.mean(err) * 255:.2f}, copy {copy * 255:.2f} levels")
