import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

a = np.arange(12).reshape(3, 4)
for name, y in (("a", a), ("a.T", a.T), ("a[::2, :]", a[::2, :]), ("a[:, ::-1]", a[:, ::-1])):
    c, f = y.flags.c_contiguous, y.flags.f_contiguous
    print(f"{name:10s} shape {y.shape!s:8s} strides {y.strides!s:10s} C {c!s:5s} F {f}")

s = np.arange(6.0)
w = sliding_window_view(s, 3)
print("windows", w.shape, "strides", w.strides, "writeable", w.flags.writeable, "shares", np.shares_memory(s, w))
print(w.tolist())
