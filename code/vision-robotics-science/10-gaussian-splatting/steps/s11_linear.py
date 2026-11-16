"""The scales learned as metres instead of logarithms of metres, same learning rate."""
import numpy as np
from splats import fitted

for linear in (False, True):
    model = fitted(init="surface", n=500, linear=linear)
    s = model.log_scale.detach().numpy()
    if linear:
        print(f"scales as metres: {(s < 0).sum()} of {s.size} below zero, "
              f"{np.isnan(s).sum()} nan, smallest |s| {np.abs(s).min():.1e}")
    else:
        print(f"scales as logarithms: smallest scale {np.exp(s).min():.1e} m")
    for step, _, held, _ in model.history[1::4]:
        print(f"  step {step:4d}: held-out {held:.1f} dB")
