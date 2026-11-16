"""Exercise 8: the camera moved by 0.5, 1 and 2 cm, for the policy trained with a fixed
camera and for the one trained with the camera randomised by up to 3 cm."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import acceptance  # noqa: E402

for shift in (0.0, 0.03):
    row = f"{'camera randomised, 3 cm' if shift else 'camera fixed':23s}:"
    for moved in (0.005, 0.01, 0.02):
        r = acceptance.result({"shift": shift, "dagger": 0}, shift=moved)
        row += f"  {moved * 100:.1f} cm {r.success.sum():3d}"
    print(row)
