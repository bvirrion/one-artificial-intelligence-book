"""LLaMA's four sizes on H100s, at 50 ms a token: what the cost per token owes to the size.
A roofline bound; no GPU ran here."""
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


CONTEXT, TPOT = 1000, 0.050
LLAMA = {"6.7B": (6.7e9, 32, 4096), "13.0B": (13.0e9, 40, 5120),
         "32.5B": (32.5e9, 60, 6656), "65.2B": (65.2e9, 80, 8192)}  # table 2
h100 = gpus()["H100 SXM"]
for name, model in LLAMA.items():
    n = 1
    while 2 * model[0] > 0.6 * n * 80e9:  # weights at most 60 % of the memory: room for KV
        n *= 2
    batch = largest_batch(h100, CONTEXT, TPOT, model, n)
    cost, rate = cost_per_million(h100, batch, CONTEXT, model=model, n=n)
    per_billion = cost / model[0] * 1e9
    print(f"{name:5} on {n} H100: batch {batch:3}, {rate:5.0f} tokens/s, "
          f"${cost:.3f} a million, ${per_billion:.4f} a billion parameters")
