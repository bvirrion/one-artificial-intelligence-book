"""Exercise: what to offer for an item the index does not hold."""
import numpy as np
import subshop as shop

users, wanted, day = shop.events(40_000, shop.CUT, 120, seed=21)
new = ~shop.KNOWN[wanted]
users, wanted, day = users[new], wanted[new], day[new]
print(f"events whose wanted item has no vector: {len(users)}")


def popular_near(wanted, day, width=0.5):
    """The K most viewed launched items of the category within a price factor e^width."""
    out = np.empty((len(wanted), shop.K), dtype=int)
    lp = np.log(shop.PRICE)
    for r, (w, d) in enumerate(zip(wanted, day, strict=True)):
        ok = np.flatnonzero((shop.CAT == shop.CAT[w]) & (shop.LAUNCH <= d)
                            & (np.arange(shop.N) != w) & (np.abs(lp - lp[w]) < width))
        if len(ok) < shop.K:
            out[r] = shop.old_rule([w], [d])[0]
        else:
            out[r] = ok[np.argsort(-shop.SEEN[ok], kind="stable")[:shop.K]]
    return out


for name, slate in (("today's rule", shop.old_rule(wanted, day)),
                    ("most viewed within a price factor 1.65", popular_near(wanted, day))):
    print(f"{name:40s} take rate {shop.take_rate(users, wanted, slate, day).mean():.3f}")
