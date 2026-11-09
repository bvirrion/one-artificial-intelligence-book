"""Exercise 8: at 262,144 tokens every size ends near 3.87. Is the limit the tokens or the updates? The same tokens
in 1,024 updates of 4 windows, against 256 updates of 16."""
from lab.scaling import GridPoint, run_point

for name in ("G1", "G3", "G4"):
    big = run_point(GridPoint.tier(name, 2**18))
    small = run_point(GridPoint.tier(name, 2**18, batch=4))
    print(f"{name}: {big['updates']} updates of 16 windows {big['held_out']:.4f}, "
          f"{small['updates']} of 4 {small['held_out']:.4f}")
