from grokking import first, run

log = run()
print(" step  train  held-out  (mirror in training  mirror held out)  weight norm")
for i, step in enumerate(log["step"]):
    if step in (0, 50, 100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000):
        print(f"{step:>5}  {log['train'][i]:.3f}  {log['test'][i]:.3f}     "
              f"{log['mirrored'][i]:.3f}              {log['unmirrored'][i]:.3f}"
              f"            {log['norm'][i]:.1f}")
fit, gen = first(log, "train"), first(log, "test")
print(f"fit at {fit}, generalised at {gen}: {gen / fit:.1f} times as many steps")
