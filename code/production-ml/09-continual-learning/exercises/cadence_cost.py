"""The weekend problem: a cadence worth paying for. Part I measures how fast the
model's cost grows with its age; Part III checks the square-root interval against
a grid of calendar cadences, each retrain costing RETRAIN dollars. The shop is the
first version's, fraud moving at half the chapter's speed, so that the move goes on
at a constant rate through days 300 to 539."""
import continual as C
import numpy as np

RETRAIN = 500  # dollars per retrain: compute, the release gate, a reviewer's time
o, X, day = C.shop(migrate=1.0)

# Part I: excess cost of a model aged a days, paired with a fresh model each week
starts = range(300, 420, 30)
weeks = range(300, 600, 7)
fresh = {w: C.fit(o, X, day, w) for w in weeks}
ages, excess = [], []
for r in starts:
    model = C.fit(o, X, day, r)
    for w in weeks:
        if w < r or w - r > 119:
            continue
        rows = (day >= w) & (day < w + 7)
        ages.append(w - r + 3)
        excess.append(C.cost(o, model(rows), rows) - C.cost(o, fresh[w](rows), rows))
ages, excess = np.array(ages, float), np.array(excess)
g = (ages @ excess) / (ages @ ages)
n = ((day >= 300) & (day <= 539)).sum() / 240
print(f"Part I: {len(ages)} model-weeks; excess cost per 1,000 grows by g = {g:.2f}"
      " a day of age")
for lo in range(0, 120, 30):
    band = (ages >= lo) & (ages < lo + 30)
    print(f"  ages {lo:3d}-{lo + 29:3d} days: mean excess {excess[band].mean():6.1f}")
print(f"orders a day n = {n:.0f}; a retrain costs ${RETRAIN}")
star = np.sqrt(2 * RETRAIN * 1000 / (n * g))
print(f"Part II: T* = sqrt(2 C 1000 / (n g)) = {star:.1f} days")

# Part III: the grid, days 300-539
rows = (day >= 300) & (day <= 539)
print("Part III: every  models  model cost  retrain cost       total")
for every in (7, 14, 21, 30, 45, 60, 120):
    block, fits = C.run(o, X, day, every, last=539)
    model_cost = C.cost_total(o, block[rows], rows)
    print(f"{every:15d}  {fits:6d}  {model_cost:10,.0f}  {RETRAIN * fits:12,.0f}"
          f"  {model_cost + RETRAIN * fits:10,.0f}")
