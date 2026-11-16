"""Raw weights against the EMA of half-life 100 along the plain run."""
import _path  # noqa: F401
from s01_ema import TRAIN_X, fid, load, sample, train

run = train("plain", TRAIN_X, 3000)
for step in range(500, 3001, 500):
    raw, ema = (fid(sample(load(run[step][h]))) for h in (0, 100))
    print(f"step {step:5,}: raw {raw:5.1f}, EMA 100 {ema:5.1f}")
