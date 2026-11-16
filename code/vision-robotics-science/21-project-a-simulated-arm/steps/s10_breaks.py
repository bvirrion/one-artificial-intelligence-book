"""Where each one breaks: a block 60 % wider than any in the demonstrations, which changes
the picture and the geometry, and a sensor that reads the block 3 cm off, which changes
only the controller's state."""
import acceptance

CHANGES = {"a wider block": {"width": 1.6}, "block read 3 cm off": {"bias": 0.03}}
for name, change in CHANGES.items():
    c = acceptance.result("controller", **change)
    p = acceptance.result({"shift": 0.0, "dagger": 0}, **change)
    print(f"{name:19s}: controller {c.success.sum():3d}, policy {p.success.sum():3d} of 100")
