"""Exercise 7: a second simulator, whose clicks follow the predicted rating of
explicit MF instead of the implicit ALS affinity."""
import numpy as np
from moviekit import upto

s = upto("s08_gap", "offline = ")
rating = s.predicted_rating(s.truth, s.users, np.tile(np.arange(s.n_items),
                                                      (s.n_users, 1)))
s.affinity = (rating - 3.5) / 1.5  # 5 stars give 1, 3.5 stars give 0
online = {n: s.launch(o)[0].sum(axis=0).mean() for n, o in s.orders.items()}
for name, clicks in online.items():
    print(f"  {name:10s} clicks in 14 days {clicks:6.2f}, "
          f"lift {clicks / online['popularity'] - 1:+.2f}")
