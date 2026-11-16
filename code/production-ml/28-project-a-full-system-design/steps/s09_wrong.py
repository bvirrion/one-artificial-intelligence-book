"""What the design got wrong: the ranker raises takes, the goal is revenue, and the two
part when the substitutes taken are cheaper (chapter 28)."""
import numpy as np
import subshop as shop
import torch

ranker = shop.train_ranker()
users, wanted, day = shop.events(5_000, shop.CUT, 120, seed=11)
keep = shop.KNOWN[wanted]
users, wanted, day = users[keep], wanted[keep], day[keep]
cands = shop.candidates(wanted, day)
with torch.no_grad():  # the ranker's chance of a take at the top, per candidate
    x = torch.tensor(shop.features(users, wanted, cands), dtype=torch.float32)
    p = torch.sigmoid(ranker(x)).numpy()
value = p * shop.PRICE[cands]  # expected revenue of offering each candidate
by_value = np.take_along_axis(cands, np.argsort(-value, axis=1)[:, :shop.K], axis=1)
SLATES = {"old rule": shop.old_rule(wanted, day),
          "ranker, by take": shop.rank(ranker, users, wanted, cands),
          "ranker, by revenue": by_value}
base = None
print("slates on test days   take rate  price recovered  $ per order  vs old rule")
for name, slate in SLATES.items():
    take = shop.take_rate(users, wanted, slate, day).mean()
    share = shop.recovered(users, wanted, slate, day)
    dollars = np.mean(share * shop.PRICE[wanted])
    base = dollars if base is None else base
    print(f"{name:20s} {take:10.3f} {share.mean():16.3f} {dollars:12.3f}"
          f" {dollars / base - 1:+11.1%}")
