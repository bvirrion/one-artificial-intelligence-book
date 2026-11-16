"""Exercise 5: is the EGNN's error the price of its input? The distance network given the
squared distance as one number, as the EGNN is, instead of 16 radial features."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import mol3d  # noqa: E402
import nets3d  # noqa: E402
import torch  # noqa: E402

types, pos, energy, _ = mol3d.sample(500, 1)
for name, options in (("radial features", {}), ("squared distance", {"raw": True})):
    model = nets3d.train("distance", 1_000, **options)
    with torch.no_grad():
        print(f"distances, {name:16s}: test error {(model(types, pos) - energy).abs().mean():.3f}")
egnn = nets3d.train("egnn", 1_000)
with torch.no_grad():
    print(f"EGNN, squared distance      : test error {(egnn(types, pos) - energy).abs().mean():.3f}")
