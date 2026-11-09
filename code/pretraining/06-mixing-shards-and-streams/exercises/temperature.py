"""Exercise 2: mixture weights by temperature, w proportional to (tokens)^(1/tau), and what each does to the epochs."""
from lab.runcache import cache_dir
from lab.shards import read_manifest

T, B, STEPS = 64, 16, 2000
manifest = read_manifest(cache_dir() / "pretraining-06" / "shards")
windows = {}
for s in manifest.shards:  # the windows a shard yields: one every T tokens while T + 1 remain
    windows[s.domain] = windows.get(s.domain, 0) + len(range(0, s.tokens - T, T))
total = sum(windows.values())
print("windows per domain:", windows, f"total {total:,}")
for tau in (1, 2, 5, float("inf")):
    raw = {d: n ** (0 if tau == float("inf") else 1 / tau) for d, n in windows.items()}
    weights = {d: v / sum(raw.values()) for d, v in raw.items()}
    first = min(windows, key=lambda d: windows[d] / weights[d])
    print(f"tau {tau}: weights " + " ".join(f"{d} {w:.3f}" for d, w in weights.items()))
    epochs = " ".join(f"{d} {STEPS * B * w / windows[d]:.2f}" for d, w in weights.items())
    end = windows[first] / (B * weights[first])
    print(f"   epochs in {STEPS} steps: {epochs}; {first} ends its first epoch at step {end:,.0f}")
