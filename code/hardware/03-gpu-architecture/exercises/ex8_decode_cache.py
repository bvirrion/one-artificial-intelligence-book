"""Exercise 8: a decode step of BASE reads the weights once, and each sequence's KV cache too:
2 x layers x context x d floats a sequence. FLOPs a byte, against the batch and the context."""
from lab.accounting import parameters
from lab.base_model import BASE

p = parameters(BASE)
P = p["total"] - p["token"] - p["position"]
BALANCE = 19.5e12 / 1555e9                        # A100 FP32 FLOPs per byte read, data sheet

print(f"the A100's FP32 balance: {BALANCE:.1f} FLOPs a byte")
print("batch  context  weight bytes  cache bytes  FLOPs a byte")
for B in (1, 64, 512):
    for T in (16, 128):
        cache = 4 * B * 2 * BASE.layers * T * BASE.d
        flops = B * (2 * P + BASE.layers * 4 * T * BASE.d)    # weights, then scores and sums
        data = 4 * P + cache
        print(f"{B:5d} {T:8d} {4 * P:13,d} {cache:12,d} {flops / data:13.1f}")
