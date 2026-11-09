import numpy as np

print("dtype     bytes    largest     eps       digits   10M numbers")
for name in ("float16", "float32", "float64"):
    info = np.finfo(name)
    size = np.dtype(name).itemsize
    print(f"{name:8s} {size:4d} {float(info.max):11.3g} {float(info.eps):9.3g}",
          f"{info.precision:6d} {10_000_000 * size / 1e6:9.0f} MB")

k = np.arange(1, 10_000_001, dtype=np.float64)
print("the hook in float64, up:  ", np.cumsum(1 / k)[-1])
print("the hook in float64, down:", np.cumsum((1 / k)[::-1])[-1])
print("default dtype of np.array([1.5]):", np.array([1.5]).dtype)
