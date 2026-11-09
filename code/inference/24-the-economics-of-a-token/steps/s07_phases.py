"""A prompt token against an output token on an H100: prefill is bound by arithmetic and
decode by memory. Their bounds' ratio beside the ratio of six public prices."""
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


h100 = gpus()["H100 SXM"]
decode = cost_per_million(h100, largest_batch(h100, 1000, 0.050), 1000)[0]
for mfu in (1.0, 0.5):
    prefill = prefill_per_million(h100, mfu)
    print(f"H100, 6.7B, prefill at {mfu:.0%} of peak: ${prefill:.4f} a million prompt "
          f"tokens; decode ${decode:.3f}: x{decode / prefill:.1f}")
for row in api_prices():
    ratio = float(row["output"]) / float(row["input"])
    print(f"{row['provider']:9} {row['model']:17} input ${row['input']:>5}, "
          f"output ${row['output']:>5}: x{ratio:.0f}")
