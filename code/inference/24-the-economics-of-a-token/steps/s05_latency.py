"""The two GPUs of step 4 compared at three bounds on the time a token, then the way a
benchmark that bounds nothing compares them. A roofline bound; no GPU ran here."""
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


CONTEXT = 1000  # tokens of context a sequence
for tpot in (0.010, 0.020, 0.050):
    row = []
    for name, gpu in gpus().items():
        batch = largest_batch(gpu, CONTEXT, tpot)
        cost = cost_per_million(gpu, batch, CONTEXT)[0]
        row.append(f"{name.split()[0]} batch {batch:3} ${cost:.3f}")
    print(f"at most {1000 * tpot:2.0f} ms a token: {';  '.join(row)}")
a100, h100 = gpus().values()  # a benchmark that lets each run at the batch it likes
for gpu, batch in ((a100, 127), (h100, 16)):
    rate = cost_per_million(gpu, batch, CONTEXT)[1]
    ms = 1000 * step_seconds(gpu, batch, CONTEXT)
    print(f"{gpu['name']:13} at batch {batch:3}: {rate:4.0f} tokens/s, {ms:4.1f} ms a token")
