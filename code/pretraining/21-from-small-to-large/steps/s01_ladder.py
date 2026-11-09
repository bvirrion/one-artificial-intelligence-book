from dataclasses import replace

from lab.scaling import LADDER, flops_per_token, run_point, size_of

print(f"{'model':7s}{'parameters':>11s}{'tokens':>11s}{'tokens/param':>14s}{'FLOPs':>10s}"
      f"{'seed 1':>9s}{'seed 2':>9s}{'seconds':>9s}")
for p in LADDER:  # G4's point is the core grid's; G1's and G3's train in about 10 and 60 s a seed
    runs = [run_point(replace(p, seed=s)) for s in (1, 2)]
    P = size_of(p)
    print(f"{p.name:7s}{P:11,}{p.tokens:11,}{p.tokens / P:14.1f}{flops_per_token(p) * p.tokens:10.2e}"
          f"{runs[0]['held_out']:9.4f}{runs[1]['held_out']:9.4f}{runs[0]['seconds']:9.1f}")
