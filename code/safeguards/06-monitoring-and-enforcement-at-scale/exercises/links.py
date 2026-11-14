"""Exercise 5: linking by junk words only, by timing only, by both, and by timing without the chance correction
(excess 0): the groups of two or more accounts, and how many honest accounts are in them."""
import lab.abuse as ab
from common import setup

tr, sig, flag = setup()
own = tr.owner()
for name, kw in (("junk words only", {"use": ("suffix",)}), ("timing only", {"use": ("timing",)}),
                 ("both", {}), ("timing, no chance correction", {"use": ("timing",), "excess": 0.0})):
    group = ab.link_accounts(tr, sig["junk"], **kw)
    sizes = {}
    for a, g in group.items():
        sizes.setdefault(g, []).append(a)
    big = [m for m in sizes.values() if len(m) > 1]
    honest = sum(own[a] < 0 for m in big for a in m)
    print(f"{name:<29} groups {len(big):>3}, largest {max(map(len, big)) if big else 0:>5},"
          f" honest accounts in groups {honest}")
