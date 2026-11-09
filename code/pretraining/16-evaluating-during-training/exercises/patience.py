"""Exercise 8: early stopping on the run past its best. Stop when the loss on n fixed windows has not improved for
`patience` evaluations, every 100 updates; keep the best checkpoint seen. What does each rule keep, and how much
training does it save?"""
import numpy as np
from _step import run

ns = run("s08_pick.py", stop="rng = np.random")
L, full = ns["L"], ns["full"]
rng = np.random.default_rng(2)
print("windows  patience   kept checkpoint's true loss (mean over 500 window sets)   updates trained   best possible")
for n in (16, 256):
    for patience in (1, 3, 5):
        kept, trained = [], []
        for _ in range(500):
            est = L[:, rng.choice(L.shape[1], n, replace=False)].mean(1)
            best, since = 0, 0
            for i in range(1, len(est)):
                best, since = (i, 0) if est[i] < est[best] else (best, since + 1)
                if since == patience:
                    break
            kept.append(full[best])
            trained.append(100 * (i + 1))
        print(f"{n:7d}{patience:10d}{np.mean(kept):40.4f}{np.mean(trained):28.0f}{full.min():16.4f}")
