"""What one training step holds for its backward pass, and the bound the trainer checks
before its first step: 512 rays, 4,096 rays, and every pixel of the 40 pictures at once."""
from roomnerf import CAP, DEFAULTS, _train, activation_bytes, all_rays, cameras

o, d, _ = all_rays(cameras())
for n in (512, 4096, len(o)):
    need = activation_bytes(n)
    verdict = "fits" if need <= CAP else f"over the {CAP / 1e9:.1f} GB cap"
    print(f"{n:>7,} rays x 48 samples: {need / 1e9:6.2f} GB of activations, {verdict}")
try:
    _train({**DEFAULTS, "batch": len(o)})
except SystemExit as stop:
    print(f"trainer stopped before its first step: {stop}")
