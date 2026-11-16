"""Exercise 8: the block-rate trigger on a shop whose fraud does not move."""
import continual as C

o, X, day = C.shop(migrate=0.0)
rows = (day >= 300) & (day <= 539)
print("quiet shop, days 300-539   models  cost per 1,000")
for name, (block, fits) in (("every 30 days", C.run(o, X, day, 30, last=539)),
                            ("trigger at 2.0 sd", C.triggered(o, X, day, z=2.0)),
                            ("trigger at 1.5 sd", C.triggered(o, X, day, z=1.5))):
    print(f"{name:26s} {fits:6d}  {C.cost(o, block[rows], rows):14.0f}")
