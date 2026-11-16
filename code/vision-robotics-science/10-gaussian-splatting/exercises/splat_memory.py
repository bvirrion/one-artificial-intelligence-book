"""Exercise 3: bytes per splat, ours (colour only) and with degree-3 spherical harmonics,
in 32-bit floats; a model of 3 million splats; and the chapter's 63,236-weight NeRF."""
import _load  # noqa: F401

ours = 3 + 3 + 4 + 3 + 1                      # mean, scales, quaternion, colour, opacity
sh = 3 + 3 + 4 + 1 + 3 * 16                    # degree 3: 16 coefficients per channel
for name, n in (("ours", ours), ("spherical harmonics of degree 3", sh)):
    print(f"{name}: {n} numbers, {4 * n} bytes; 3 million splats: {3e6 * 4 * n / 1e6:.0f} MB")
print(f"the NeRF of chapter 9: {63236 * 4 / 1e3:.0f} kB")
