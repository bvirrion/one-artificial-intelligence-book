"""Exercise 3: real steps against total updates for the three Dyna settings of s10."""
for n, real in ((0, 4760), (5, 1343), (50, 1102)):
    print(f"n = {n:2d}: {real:5d} real steps, {real * (n + 1):6d} updates; {real / 4760:.0%} of the real steps of "
          f"n = 0, {real * (n + 1) / 4760:.1f} times its updates")
