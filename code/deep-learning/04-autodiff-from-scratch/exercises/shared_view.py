"""Changing .data before the backward pass: rebinding against writing in place."""
import contextlib
import io
import runpy
from pathlib import Path

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "steps" / "s16_unbroadcast.py"), run_name="exercise")
Tensor, backward = ns["Tensor"], ns["backward"]

a, b = Tensor(np.array([1.0, 2.0])), Tensor(np.array([3.0, 4.0]))
y = (a * b).sum()
print("value", y.data, " true da", b.data)
b.data = b.data + 100.0
backward(y)
print("rebind b.data, then backward: da", a.grad, " (the closure kept the old array)")

a, b = Tensor(np.array([1.0, 2.0])), Tensor(np.array([3.0, 4.0]))
y = (a * b).sum()
b.data += 100.0
backward(y)
print("write in place, then backward: da", a.grad, " (the closure holds this array)")
print("y still says", y.data, " and the two now disagree")
