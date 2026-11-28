"""The chain of s09, y = relu(0.5 x + 1) * x on 32 Mi floats, run on the whole arrays and then
one chunk of 64 Ki floats at a time, so that each chunk's intermediates stay in L2."""
import torch
from lab.timing import interleave

torch.set_num_threads(1)
n, chunk = 2**25, 2**16
x, y = torch.randn(n), torch.empty(n)
t1, t2, t3 = (torch.empty(n) for _ in range(3))
c1, c2, c3 = (torch.empty(chunk) for _ in range(3))


def chain(x, y, t1, t2, t3):
    torch.mul(x, 0.5, out=t1)
    torch.add(t1, 1.0, out=t2)
    torch.clamp_min(t2, 0.0, out=t3)
    torch.mul(t3, x, out=y)


def whole():
    chain(x, y, t1, t2, t3)


def chunked():
    for s in range(0, n, chunk):
        chain(x[s:s + chunk], y[s:s + chunk], c1, c2, c3)


t = interleave({"whole arrays": whole, "chunks of 64 Ki": chunked}, rounds=5, repeat=3)
ref = y.clone()
whole()
assert torch.equal(ref, y)  # same answer either way
for name, timing in t.items():
    print(f"{name:16s} {timing.median * 1e3:6.1f} ms")
print(f"calls of each operator: 1 against {n // chunk}")
