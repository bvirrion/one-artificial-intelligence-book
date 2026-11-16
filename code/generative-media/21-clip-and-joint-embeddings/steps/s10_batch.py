"""Batch size: 16, 128 or 512 pairs a step (cached runs; 512 for a quarter of the steps, the
same pairs seen). Recall at 1 on held-out combinations, and seconds per pass over 20,000."""
from common import UNSEEN, recall
from lab import clip_small

if __name__ == "__main__":
    print("batch   negatives   steps   i2t@1    t2i@1    s per 20,000 pairs")
    for name in ("batch_16", "learned", "batch_512"):
        cfg = clip_small.CONFIGS[name]
        model, run = clip_small.clip_model(name)
        r = recall(model, UNSEEN)
        per_pass = run["seconds"] / (cfg["steps"] * cfg["batch"] / cfg["n"])
        b = cfg["batch"]
        i2t, t2i = r["i2t@1"], r["t2i@1"]
        print(f"{b:5d}   {b - 1:9d}   {cfg['steps']:5d}   {i2t:5.1f}%   {t2i:5.1f}%"
              f"   {per_pass:8.1f}")
