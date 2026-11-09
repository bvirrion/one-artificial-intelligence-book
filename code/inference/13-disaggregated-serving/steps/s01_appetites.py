from lab.accounting import parameters
from lab.base_model import BASE
from lab.gpt import GPTConfig

LLAMA = GPTConfig(32000, 4096, 32, 32, 2048)  # LLaMA 6.7B's width, heads and depth (ch. 9)
RIDGE = 312e12 / 2039e9  # A100 SXM: FLOPs per byte above which a pass is compute-bound


def appetite(cfg, new, rows, context, width):
    """FLOPs and bytes of one forward pass: new tokens in each of rows sequences after context
    tokens. Every weight is read once a pass, each sequence reads its keys and values."""
    p = parameters(cfg)
    weights = p["total"] - p["token"] - p["position"]  # embeddings are looked up
    seen = context + new / 2  # what a new token attends to, on average
    flops = rows * new * (2 * weights + 4 * cfg.layers * cfg.d * seen)
    kv = rows * 2 * cfg.layers * cfg.d * (context + new)
    return flops, width * (weights + kv)  # width: bytes per number


CASES = [("BASE, 4 bytes", BASE, 4, 96, 16), ("6.7B, 2 bytes", LLAMA, 2, 1024, 64)]
print("model           pass                           GFLOP   MB touched  FLOPs per byte")
for name, cfg, width, prompt, batch in CASES:
    for label, new, rows, context in [(f"prefill of {prompt}", prompt, 1, 0),
                                      (f"decode, 1 row at {prompt}", 1, 1, prompt),
                                      (f"decode, {batch} rows at {prompt}", 1, batch, prompt)]:
        flops, nbytes = appetite(cfg, new, rows, context, width)
        print(f"{name:15} {label:26} {flops / 1e9:9.3f} {nbytes / 1e6:12.2f}"
              f" {flops / nbytes:15.1f}")
print(f"A100 SXM: 312 TFLOP/s at 16 bits over 2,039 GB/s: compute-bound above {RIDGE:.0f}")
