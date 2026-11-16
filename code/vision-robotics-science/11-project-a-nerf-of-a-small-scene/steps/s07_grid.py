"""The occupancy grid: the first run again with empty cells skipped, then the second ring
with the grid and as many steps as fit the budget; time per step, the share of the grid's
cells left occupied, and the acceptance test."""
from acceptance import check
from roomnerf import trained

RUNS = (("first run", {}), ("first run, grid", {"grid": True}),
        ("second ring, grid, 15,000 steps", {"high": 20, "grid": True, "steps": 15000}))
for name, change in RUNS:
    model = trained(**change)
    steps = model.settings["steps"]
    cells = f"{model.history[-1][5]:.0%} of cells occupied" if model.grid else "no grid"
    above, passed = check(model, model.seconds)
    print(f"{name}: {steps:,} steps in {model.seconds / 60:.1f} min, "
          f"{1000 * model.seconds / steps:.0f} ms per step")
    print(f"  {cells}; from above {above:.1f} dB: {'PASS' if passed else 'FAIL'}")
