"""s11's dispatcher with one more key, Autocast, between Logging and Autograd: under it,
mul rounds its inputs to float16 first, as PyTorch's autocast runs chosen operators in a
lower precision. lab.micro computes in float64, so the rounding is the whole effect."""
import common  # noqa: F401
import numpy as np
import s11_tiny_dispatch as tiny

tiny.ORDER = ("Logging", "Autocast", "Autograd", "CPU")


@tiny.register("mul", "Autocast")
def autocast_mul(op, a, b):
    rounded = []
    for t in (a, b):
        r = tiny.tensor(t.data.astype(np.float16).astype(np.float64))
        r.keys = t.keys
        rounded.append(r)
    with tiny.excluded("Autocast"):
        return tiny.dispatch(op, *rounded)


w, x = tiny.tensor(np.array([0.1, 0.2, 0.3])), tiny.tensor(np.array([3.0, 3.0, 3.0]))
exact = tiny.dispatch("mul", w, x)
tiny.TRACE.clear()
tiny.INCLUDED.add("Autocast")
z = tiny.dispatch("mul", w, x)
tiny.INCLUDED.discard("Autocast")
print("path: " + " -> ".join(tiny.TRACE))
print(f"float64 {exact.data.tolist()}")
print(f"autocast {z.data.tolist()}, largest difference {np.abs(z.data - exact.data).max():.1e}")
