from lab.scaling import GRIDS, LADDER, run_point, size_of

print(f"{'model':10s}{'d':>5s}{'heads':>6s}{'blocks':>7s}{'parameters':>12s}"
      f"{'tokens':>11s}{'peak':>9s}{'held-out':>10s}{'seconds':>9s}")
for base in LADDER[1:]:  # G3 and G4, each against a deeper and a wider model of about its size
    for p in sorted([base] + [q for q in GRIDS["shapes"] if q.tokens == base.tokens], key=lambda q: -q.blocks):
        r = run_point(p)
        print(f"{p.name:10s}{p.d:5d}{p.heads:6d}{p.blocks:7d}{size_of(p):12,}"
              f"{p.tokens:11,}{p.config().peak:9.2e}"
              f"{r['held_out']:10.4f}{r['seconds']:9.1f}")
