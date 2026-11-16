"""A post-hoc average: the mean of saved raw snapshots, against the EMAs of the same run."""
import _path  # noqa: F401
from s01_ema import TRAIN_X, fid, load, sample, train

run = train("plain", TRAIN_X, 3000)
for first in (2000, 1000):
    steps = [s for s in run if s >= first]
    mean = {k: sum(run[s][0][k] for s in steps) / len(steps) for k in run[3000][0]}
    print(f"mean of the raw weights at steps {steps}: FID {fid(sample(load(mean))):5.1f}")
