from search import BASE, final, pool

method = pool(method=True)[:60]  # the method's own search: 60 random settings
grid = [{**BASE, "lr": lr} for lr in (1e-3, 3e-3, 1e-2, 3e-2)]  # the baseline: 4 rates
best_m, best_b = max(method, key=final), max(grid, key=final)
print(f"method, best of 60:   {100 * final(best_m):.2f}  lr {best_m['lr']}, "
      f"smoothing {best_m['smooth']}")
print(f"baseline, best of 4:  {100 * final(best_b):.2f}  lr {best_b['lr']}")
print(f"gain: {100 * (final(best_m) - final(best_b)):+.2f} points")
