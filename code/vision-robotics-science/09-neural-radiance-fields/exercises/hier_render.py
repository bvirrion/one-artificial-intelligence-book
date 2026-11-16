"""Exercise 8: is the hierarchical field worse, or its samples? Both fields of s11 rendered on
the held-out views with 48 and 192 midpoints and with 24 + 24 and 48 + 48 hierarchical
samples; and their held-out PSNR every 500 steps of training."""
import _load  # noqa: F401
import numpy as np
from nerf import cameras, psnr, render, trained, views

held = cameras(held_out=True)
truth = views(held)
for name, model in (("trained stratified", trained(L=6)),
                    ("trained hierarchical", trained(L=6, rule="hierarchical"))):
    for rule, n in (("midpoint", 48), ("midpoint", 192), ("hierarchical", 48),
                    ("hierarchical", 96)):
        out = np.stack([render(model, c, n=n, rule=rule) for c in held])
        print(f"{name}, rendered {rule} {n:3d}: {psnr(out, truth):.1f} dB")
    print(f"{name}, held-out every 500 steps:", " ".join(f"{h[2]:.1f}" for h in model.history))
