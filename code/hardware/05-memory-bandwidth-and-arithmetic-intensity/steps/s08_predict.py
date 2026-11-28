"""The roofline as a prediction: each kernel's time from its FLOPs and bytes alone,
max(FLOPs / peak, bytes / bandwidth), against the time measured on one core."""
import torch
from lab.timing import measure
from laptop_roof import laptop_roof

torch.set_num_threads(1)
n = 2**25
x, b, y = torch.randn(n), torch.randn(n), torch.empty(n)
small_x, small_b, small_y = x[:2**15].clone(), b[:2**15].clone(), y[:2**15].clone()  # 384 KiB
rows, w, z = x.view(-1, 1024), torch.ones(1024), torch.zeros(1024)
mean, rstd = torch.empty(n // 1024, 1), torch.empty(n // 1024, 1)
KERNELS = {  # name: (call, FLOPs by lab.accounting's rules, bytes read and written once)
    "triad": (lambda: torch.add(b, x, alpha=3.0, out=y), 2 * n, 12 * n),
    "triad, in L2": (lambda: torch.add(small_b, small_x, alpha=3.0, out=small_y),
                     2**16, 12 * 2**15),
    "GELU": (lambda: torch.ops.aten.gelu.out(x, out=y), n, 8 * n),
    "softmax": (lambda: torch.ops.aten._softmax.out(rows, -1, False, out=y.view(-1, 1024)),
                3 * n, 8 * n),
    "LayerNorm": (lambda: torch.ops.aten.native_layer_norm.out(
        rows, [1024], w, z, 1e-5, out0=y.view(-1, 1024), out1=mean, out2=rstd), 7 * n, 8 * n),
}
for k in (64, 128, 256, 512, 1024, 2048):
    p, q, r = torch.randn(k, k), torch.randn(k, k), torch.empty(k, k)
    KERNELS[f"matmul {k}"] = (lambda p=p, q=q, r=r: torch.mm(p, q, out=r), 2 * k**3, 12 * k**2)

roof = laptop_roof()
print(roof)
print(f"{'kernel':13s} {'limit':>7s} {'predicted':>11s} {'measured':>11s} {'ratio':>6s}")
for name, (call, flops, nbytes) in KERNELS.items():
    t = measure(call, repeat=15 if flops < 4e9 else 5, warmup=3).median
    guess = roof.predict(flops, nbytes)
    print(f"{name:13s} {roof.limit(flops, nbytes):>7s} {guess * 1e3:8.4f} ms "
          f"{t * 1e3:8.4f} ms {t / guess:6.2f}")
