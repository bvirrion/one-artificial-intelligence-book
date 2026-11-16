"""Stage 3b: a ranker over the candidates, trained on offers taken and declined, against
one trained on offers taken only (chapter 28)."""
import numpy as np
import subshop as shop

ranker = shop.train_ranker()  # every slot reached, taken or not, examination modelled
users, wanted, day, slates, _, taken = shop.logged()
hit = taken >= 0  # a log of offers taken has no declines: random items as negatives
pos = shop.features(users[hit], wanted[hit], slates[hit, taken[hit]][:, None])[:, 0]
other = np.random.default_rng(0).integers(0, shop.N, (hit.sum(), 4))
other = np.where(shop.KNOWN[other], other, 0)
neg = shop.features(users[hit], wanted[hit], other).reshape(-1, 5)
label = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
taken_only = shop.fit_ranker(np.r_[pos, neg], label)

users, wanted, day = shop.events(5_000, shop.CUT, 120, seed=11)
keep = shop.KNOWN[wanted]
users, wanted, day = users[keep], wanted[keep], day[keep]
cands = shop.candidates(wanted, day)
truth = shop.accept_prob(users, wanted, cands, day)  # only the simulator knows it
SLATES = {"old rule": shop.old_rule(wanted, day),
          "ranker, taken only": shop.rank(taken_only, users, wanted, cands),
          "ranker, taken and declined": shop.rank(ranker, users, wanted, cands),
          "best 3 of the 50 (simulator)":
              np.take_along_axis(cands, np.argsort(-truth, axis=1)[:, :3], axis=1)}
print("slates on test days           take rate  price recovered  dearer  price ratio")
for name, slate in SLATES.items():
    ratio = shop.PRICE[slate] / shop.PRICE[wanted][:, None]
    print(f"{name:28s} {shop.take_rate(users, wanted, slate, day).mean():9.3f}"
          f" {shop.recovered(users, wanted, slate, day).mean():16.3f}"
          f" {np.mean(ratio > 1):7.3f} {np.exp(np.log(ratio).mean()):12.2f}")
