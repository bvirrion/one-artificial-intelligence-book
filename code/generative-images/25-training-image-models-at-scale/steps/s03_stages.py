from s01_ema import TRAIN_X, fid, load, sample, train

LOW = 2000  # steps at 8 x 8: a quarter of the pixels, counted as a quarter of the compute


def compute(step, staged):
    """Compute spent by `step`, in steps at 16 x 16."""
    return min(step, LOW) / 4 + max(0, step - LOW) if staged else step


if __name__ == "__main__":
    plain = train("plain", TRAIN_X, 3000)
    staged = train("staged", TRAIN_X, LOW + 2500, size=lambda step: 8 if step <= LOW else 16)
    print("compute (steps at 16 x 16)   16 x 16 throughout   8 x 8, then 16 x 16")
    for units in (500, 1000, 1500, 2000, 2500, 3000):
        step = next(s for s in staged if compute(s, True) == units)
        a, b = fid(sample(load(plain[units][100]))), fid(sample(load(staged[step][100])))
        print(f"{units:26,}   {a:18.1f}   {b:19.1f}")
