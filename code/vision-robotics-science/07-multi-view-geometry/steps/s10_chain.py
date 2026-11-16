"""Five views half a metre apart, in 20 scenes. Chain the two-view poses of neighbours,
the first step taken as known; how far each chained camera ends from the true one, median
over scenes."""
import numpy as np
from geometry import angle, chain, in_first_frame, views

STEPS = (0.0, 0.5, 1.0, 1.5, 2.0)
off, turn = [], []
for seed in range(20):
    _, cams, uvs = views(steps=STEPS, seed=seed)
    est, _ = chain(uvs, first_step=0.5)
    true = in_first_frame(cams)
    off.append([np.linalg.norm(R.T @ t - R_.T @ t_)
                for (R, t), (R_, t_) in zip(est, true, strict=True)])
    turn.append([angle(R, R_) for (R, _), (R_, _) in zip(est, true, strict=True)])
for i in range(len(STEPS)):
    print(f"view {i + 1}: position off by {np.median(np.array(off)[:, i]) * 1000:4.0f} mm,"
          f" rotation off by {np.median(np.array(turn)[:, i]):.2f} degrees")
