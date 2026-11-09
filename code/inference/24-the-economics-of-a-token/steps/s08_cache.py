"""What a cached prompt token saves and what keeping it costs, on an H100 at 6.7B: a hit
skips the prefill, and holding the keys and values takes memory for as long as they live."""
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


def prefill_per_million(gpu, mfu=1.0, model=LLAMA_7B):
    """Dollars a million prompt tokens: prefill is arithmetic, at mfu of the peak."""
    peak = float(gpu["fp16_sparse_tflops"]) * 1e12 / 2 * mfu
    seconds = 2 * model[0] / peak  # a token's multiply-adds, two FLOPs each
    return float(gpu["price_gpu_hour"]) / 3600 * seconds * 1e6


def api_prices():
    return list(csv.DictReader((DATA / "api_prices_2026-11.csv").open()))


def kept_per_million(gpu, seconds, model=LLAMA_7B):
    """Dollars to hold a million tokens' keys and values in the GPU's memory for seconds,
    charging memory its share of the GPU's price."""
    params, layers, width = model
    gb = 2 * layers * width * 2 * 1e6 / 1e9  # a million tokens' keys and values
    return float(gpu["price_gpu_hour"]) / float(gpu["memory_gb"]) * gb * seconds / 3600


h100 = gpus()["H100 SXM"]
prefill = prefill_per_million(h100, 0.5)
print(f"recomputing a million prompt tokens at 50 % of peak: ${prefill:.4f}")
for seconds in (1, 5, 60, 300, 3600):
    kept = kept_per_million(h100, seconds)
    print(f"keeping them {seconds:4} s in GPU memory: ${kept:8.4f}, x{kept / prefill:6.1f}")
even = prefill / kept_per_million(h100, 1)
print(f"break-even: a hit pays if it comes within {even:.1f} s")
