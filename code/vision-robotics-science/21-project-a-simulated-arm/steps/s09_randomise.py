"""Demonstrations with the camera moved at random, up to 3 cm either way, in every episode:
domain randomisation against the camera's shift."""
import acceptance

for shift in (0.0, 0.03):
    settings = {"shift": shift, "dagger": 0}
    row = f"{'camera randomised, 3 cm' if shift else 'camera fixed':23s}:"
    for moved in (0.0, 0.02, 0.04):
        r = acceptance.result(settings, **({"shift": moved} if moved else {}))
        row += f"  moved {moved * 100:.0f} cm {r.success.sum():3d}"
    print(row)
