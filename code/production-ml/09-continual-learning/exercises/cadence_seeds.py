"""Exercise 4: step s11's calendar cadences on the chapter's shop and two others."""
import continual as C

print("seed  never  every 30  every 7   (cost per 1,000, days 300-539)")
for seed in (0, 1, 2):
    o, X, day = C.shop(seed=seed)
    rows = (day >= 300) & (day <= 539)
    costs = [C.cost(o, C.run(o, X, day, every, last=539)[0][rows], rows)
             for every in (None, 30, 7)]
    print(f"{seed:4d}  {costs[0]:5.0f}  {costs[1]:8.0f}  {costs[2]:7.0f}")
