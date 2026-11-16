"""Exercise 6: CUPED on problems solved per user, with the same count over the four
weeks before the test as the covariate."""
import numpy as np
from kit import NEW, OLD, TEST, expsim, product

arm = expsim.assign(np.arange(product.USERS), "assistant-v2")
conv, people = product.simulate(OLD, NEW, arm=arm)
who = np.flatnonzero(people["eligible"])
a = arm[who]
y = product.per_user(conv, "solved", TEST)[who]
x = product.per_user(conv, "solved", range(product.LAUNCH - 4, product.LAUNCH))[who]
print(f"correlation of before and during: {np.corrcoef(x, y)[0, 1]:.3f}; "
      f"{np.mean(x == 0):.2f} of users have nothing before (new or idle)")
for name, v in (("plain", y), ("CUPED", expsim.cuped(y, x))):
    r = expsim.difference(v, a)
    print(f"{name:6s} {r.estimate:+.3f} [{r.low:+.3f}, {r.high:+.3f}], "
          f"half-width {r.high - r.estimate:.3f}")
