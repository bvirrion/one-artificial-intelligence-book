"""Exercise 3: why the greedy loop's slates spread out although it never explores."""
import numpy as np
from loopkit import STEPS  # noqa: F401  (puts the steps on the path)
from loopshop import N_ITEMS, N_USERS, loop

greedy = loop()
bought = np.zeros((N_USERS, N_ITEMS), dtype=bool)
print("night   items bought so far by that night's users   slots on the night-0 set")
first = np.unique(greedy["slates"][0])
for night, (users, slates, purchase) in enumerate(zip(
        greedy["users"], greedy["slates"], greedy["purchase"], strict=True)):
    if night in (0, 20, 40, 59):
        print(f"{night:5d}   {bought[users].sum(axis=1).mean():41.2f}   "
              f"{np.isin(slates, first).mean():24.3f}")
    u, k = np.nonzero(purchase)
    bought[users[u], slates[u, k]] = True
