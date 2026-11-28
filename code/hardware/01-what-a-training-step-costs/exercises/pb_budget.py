"""Weekend problem: predict BASE's step (B=8, T=128) class by class from SMALL's measured rates, then measure it.
A class with FLOPs is predicted by its FLOPs at SMALL's rate; a class without, by its operator calls at SMALL's
time a call."""
from common import class_flops, class_times
from lab.base_model import BASE, SMALL

small_t, small_c = class_times(SMALL, 16, 64)
base_t, base_c = class_times(BASE, 8, 128)
small_f, base_f = class_flops(SMALL, 16, 64), class_flops(BASE, 8, 128)
print(f"{'class':31s} {'predicted':>9s} {'measured':>9s} {'ratio':>6s}")
pred_total = 0.0
for name in base_t:
    if small_f.get(name):
        pred = base_f[name] * small_t[name] / small_f[name]
    else:
        pred = base_c[name] * small_t[name] / small_c[name]
    pred_total += pred
    print(f"{name:31s} {pred * 1e3:6.2f} ms {base_t[name] * 1e3:6.2f} ms {base_t[name] / pred:6.2f}")
print(f"{'step':31s} {pred_total * 1e3:6.2f} ms {sum(base_t.values()) * 1e3:6.2f} ms "
      f"{sum(base_t.values()) / pred_total:6.2f}")
for name in ("matrix products", "loss"):
    rate_s, rate_b = small_f[name] / small_t[name], base_f[name] / base_t[name]
    print(f"{name}: {rate_s / 1e9:.1f} GFLOP/s at SMALL, {rate_b / 1e9:.1f} at BASE")
