"""Exercise: how much exploration the log needs for the ranker to learn."""
import numpy as np
import subshop as shop

users, wanted, day = shop.events(5_000, shop.CUT, 120, seed=11)
keep = shop.KNOWN[wanted]
users, wanted, day = users[keep], wanted[keep], day[keep]
cands = shop.candidates(wanted, day)
print("exploring  take rate of the log  ranker's take rate on test days")
for explore in (0.0, 0.02, 0.1, 0.3):
    u, w, d, slates, _, taken = shop.logged(explore=explore)
    reached = np.arange(shop.K)[None, :] <= np.where(taken >= 0, taken, shop.K - 1)[:, None]
    label = (np.arange(shop.K)[None, :] == taken[:, None]).astype(float)
    exam = np.broadcast_to(shop.EXAM, slates.shape)
    model = shop.fit_ranker(shop.features(u, w, slates)[reached], label[reached],
                            exam[reached])
    test = shop.take_rate(users, wanted, shop.rank(model, users, wanted, cands), day)
    print(f"{explore:9.2f} {np.mean(taken >= 0):21.3f} {test.mean():32.3f}")
