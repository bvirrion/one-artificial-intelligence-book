"""torch.jit.trace of BASE's first block on windows of 64 tokens, then called at other
lengths: does the trace carry the length as a value or as a constant?"""
import warnings

import common  # noqa: F401
import torch
from graphs import block

model = block()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    traced = torch.jit.trace(model, torch.randn(2, 64, 128))
print("warnings:", sorted({w.category.__name__ for w in caught}))
with torch.no_grad():
    for T in (64, 32, 100, 128):
        x = torch.randn(2, T, 128)
        print(f"T {T:3d}: largest difference from eager {(traced(x) - model(x)).abs().max():.1e}")
