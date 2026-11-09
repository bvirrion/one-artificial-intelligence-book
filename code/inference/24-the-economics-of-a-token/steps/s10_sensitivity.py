"""Which input moves the cost of a token most: each of five varied alone over a stated
range, the others at the base case, for 6.7B on an H100. A roofline bound."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[4] / "data" / "inference"
LLAMA_7B = (6.7e9, 32, 4096)  # parameters, layers, width: LLaMA's table 2 (chapter 9)


def gpus():
    rows = csv.DictReader((DATA / "gpus_2026-11.csv").open())
    return {row["name"]: row for row in rows}


def step_seconds(gpu, batch, context, model=LLAMA_7B, n=1):
    """A decode step of batch sequences of context tokens, on n GPUs that share it evenly."""
    params, layers, width = model
    kv = 2 * layers * width * 2  # bytes of keys and values a token of context, 16-bit
    bandwidth = n * float(gpu["bandwidth_gbs"]) * 1e9
    peak = n * float(gpu["fp16_sparse_tflops"]) * 1e12 / 2  # dense: half (A100: 312 | 624)
    return (2 * params + batch * context * kv) / bandwidth + batch * 2 * params / peak


def largest_batch(gpu, context, tpot, model=LLAMA_7B, n=1):
    """The most sequences that fit beside the weights and keep a step within tpot seconds."""
    params, layers, width = model
    free = n * float(gpu["memory_gb"]) * 1e9 - 2 * params
    fits = int(free / (context * 2 * layers * width * 2))
    ok = [b for b in range(1, fits + 1) if step_seconds(gpu, b, context, model, n) <= tpot]
    return max(ok, default=0)


def cost_per_million(gpu, batch, context, utilisation=1.0, model=LLAMA_7B, n=1):
    """Dollars a million output tokens, and tokens a second, at this batch."""
    rate = batch / step_seconds(gpu, batch, context, model, n)
    hourly = n * float(gpu["price_gpu_hour"])
    return hourly / (3600 * rate * utilisation) * 1e6, rate


def cost(price=4.59, utilisation=0.263, bandwidth=1.0, context=1000, tpot=0.050):
    """Dollars a million output tokens of 6.7B on an H100, from five inputs; the defaults
    are the base case: the listed price, the autoscaled fleet's utilisation, the sheet's
    bandwidth, a context of 1,000 tokens and 50 ms a token."""
    gpu = dict(gpus()["H100 SXM"], price_gpu_hour=price)
    gpu["bandwidth_gbs"] = float(gpu["bandwidth_gbs"]) * bandwidth
    return cost_per_million(gpu, largest_batch(gpu, context, tpot), context, utilisation)[0]


RANGES = {"utilisation": (0.172, 0.49), "price": (3.0, 6.0), "bandwidth": (0.5, 1.0),
          "context": (500, 4000), "tpot": (0.020, 0.100)}  # low and high, each alone
base = cost()
print(f"base case: ${base:.3f} a million output tokens")
swings = {k: (cost(**{k: lo}), cost(**{k: hi})) for k, (lo, hi) in RANGES.items()}
for k, (lo, hi) in sorted(swings.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0])):
    print(f"{k:11} {RANGES[k][0]:>6} to {RANGES[k][1]:<6}: ${lo:.3f} to ${hi:.3f}, "
          f"swing ${abs(hi - lo):.3f}")
