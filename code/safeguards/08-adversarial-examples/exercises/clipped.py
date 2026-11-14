"""Exercise 1: why FGSM's mean change is below 8/255 -- how many pixels the clip to [0, 1] stops."""
import common  # noqa: F401
import robust as r

_, _, x, y = r.data()
model = r.net("standard")
change = (r.fgsm(model, x, y) - x).abs() * 255
full = (change > 7.99).float().mean().item()
none = (change < 0.01).float().mean().item()
dark = (x == 0).float().mean().item()
print(f"pixels moved by the full 8/255: {full:.3f}; not moved: {none:.3f}; black in the image: {dark:.3f}")
print(f"mean change {change.mean().item():.2f}/255 = 8 x {change.mean().item() / 8:.3f}")
