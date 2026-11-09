"""Exercise 8: choose a canary interval for 1,000 machines. Assumed: a canary costs as much as 2 per cent of a step;
a mercurial machine's fault fires with probability q per step and per canary. Corrupted steps before detection are
about K; the canaries cost 0.02 / K of the run."""
for q in (1e-3, 1e-4):
    for k in (10, 50, 200):
        hours = k / q / 3600
        print(f"q {q:.0e}  every {k:3d} steps  cost {0.02 / k:.4f} of the run  corrupted steps ~{k:3d}  "
              f"hours to find {hours:7.1f}")
