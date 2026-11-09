from lab.scaling import GridPoint, run_data, size_of

UNIQUE = (2**15, 2**16, 2**17, 2**18, 2**19, 2**20)
print(f"{'model':6s}{'parameters':>11s}{'fresh':>8s}" + "".join(f"{2**20 // u:>7d}x" for u in UNIQUE) + "  train 32x")
for name in ("G1", "G3", "G4"):
    p = GridPoint.tier(name, 2**20)
    fresh = run_data(p, {})["held_out"]  # the whole train split: 0.28 passes
    runs = [run_data(p, {"unique": u}) for u in UNIQUE]
    print(f"{name:6s}{size_of(p):11,}{fresh:8.4f}" + "".join(f"{r['held_out'] - fresh:+8.3f}" for r in runs)
          + f"{runs[0]['train']:11.4f}")
print("columns: held-out loss above the fresh run's, at 32 to 1 passes over the unique tokens; training loss at 32")
