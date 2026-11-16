"""Exercise 6: frame averaging. The MLP of s02, fed each molecule in its principal frame with
the four sign choices that keep it a rotation, and the four answers averaged."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import canon  # noqa: E402
import equitests  # noqa: E402
import mol3d  # noqa: E402
import nets3d  # noqa: E402
import torch  # noqa: E402

types, pos, energy, _ = mol3d.sample(500, 1)
mlp = nets3d.train("mlp", 10_000)
SIGNS = torch.tensor([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], dtype=torch.float32)


def canonical_only(t, p):
    return mlp(t, canon.canonical(p))


def averaged(t, p):
    x = canon.canonical(p)
    return torch.stack([mlp(t, x * s) for s in SIGNS]).mean(0)


with torch.no_grad():
    for name, f in (("as given", mlp), ("canonical frame", canonical_only),
                    ("frame average", averaged)):
        error = (f(types, pos) - energy).abs().mean()
        print(f"{name:15s}: test error {error:.3f}, invariance gap "
              f"{equitests.invariance_gap(f, types, pos):.1e}")
