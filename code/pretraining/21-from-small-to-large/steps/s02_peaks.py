from lab.scaling import GRIDS, LADDER, run_point

PEAKS = (2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)
print(f"{'model':7s}" + "".join(f"{lr:>9g}" for lr in PEAKS) + f"{'recipe':>16s}{'best':>8s}")
best = {}
for p in LADDER:
    loss = {q.config().peak: run_point(q)["held_out"] for q in GRIDS["peaks"] if q.name == p.name}
    best[p.name] = min(loss, key=loss.get)
    recipe = p.config().peak
    print(f"{p.name:7s}" + "".join(f"{loss[lr]:9.4f}" for lr in PEAKS)
          + f"{recipe:9.3g}{run_point(p)['held_out']:7.4f}{best[p.name]:8g}")
small, large = LADDER[0].name, LADDER[-1].name
for q in GRIDS["peaks"]:
    if q.name == large and q.config().peak == best[small]:
        print(f"{small}'s best peak, {best[small]:g}, on {large}: {run_point(q)['held_out']:.4f}, against "
              f"{run_point(LADDER[-1])['held_out']:.4f} with the recipe's {LADDER[-1].config().peak:.3g}")
