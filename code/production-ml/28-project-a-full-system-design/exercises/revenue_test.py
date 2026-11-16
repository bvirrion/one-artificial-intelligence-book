"""Exercise: the next test, the ranker that orders by expected revenue."""
import numpy as np
import subshop as shop
import torch
from kit import always_valid_half, per_order, run_test
from lab import expsim

ranker = shop.train_ranker()


def by_revenue(users, wanted, day):
    cands = shop.candidates(wanted, day)
    with torch.no_grad():
        x = torch.tensor(shop.features(users, wanted, cands), dtype=torch.float32)
        value = torch.sigmoid(ranker(x)).numpy() * shop.PRICE[cands]
    return np.take_along_axis(cands, np.argsort(-value, axis=1)[:, :shop.K], axis=1)


arm = expsim.assign(np.arange(shop.WORLD.n_users), "substitutes-2")
out = run_test(arm, by_revenue)
seen = out["orders"][-1] > 0
a = arm[seen]
z = per_order(out["revenue"][-1, seen], out["orders"][-1, seen], a)
r, half = expsim.difference(z, a), always_valid_half(z, a)
print(f"revenue per order {r.control:.3f} -> {r.treatment:.3f}: "
      f"{r.estimate / r.control:+.1%}, always-valid lower bound "
      f"{(r.estimate - half) / r.control:+.1%}")
took = out["took"][-1, seen] > 0
for name in ("back", "dearer"):
    g = expsim.difference(per_order(out[name][-1, seen][took], out["took"][-1, seen][took],
                                    a[took]), a[took])
    print(f"{name} per substitute taken: {g.control:.3f} -> {g.treatment:.3f} "
          f"[{g.low:+.3f}, {g.high:+.3f}]")
