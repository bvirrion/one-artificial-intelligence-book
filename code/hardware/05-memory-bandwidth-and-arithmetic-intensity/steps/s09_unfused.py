"""A chain of four elementwise operations, y = relu(0.5 x + 1) * x, in eager torch on 32 Mi
floats. Its traffic counted two ways, against its measured time on one core."""
import torch
from lab.timing import measure
from laptop_roof import laptop_roof

torch.set_num_threads(1)
n = 2**25
x = torch.randn(n)
t1, t2, t3, y = (torch.empty(n) for _ in range(4))


def chain():  # each operation reads its inputs from memory and writes its result back
    torch.mul(x, 0.5, out=t1)
    torch.add(t1, 1.0, out=t2)
    torch.clamp_min(t2, 0.0, out=t3)  # relu
    torch.mul(t3, x, out=y)


roof = laptop_roof()
flops = 4 * n  # one per element per operation (relu counted as one)
compulsory = 8 * n  # read x once, write y once
every = (8 + 8 + 8 + 12) * n  # each intermediate written, then read by the next operation
t = measure(chain, repeat=10, warmup=2).median
print(f"measured                          {t * 1e3:6.1f} ms")
for name, nbytes in (("compulsory bytes", compulsory), ("every intermediate", every)):
    guess = roof.predict(flops, nbytes)
    print(f"predicted from {name:18s} {guess * 1e3:6.1f} ms ({nbytes / 2**20:,.0f} MiB), "
          f"measured / predicted {t / guess:4.2f}")
