"""Exercise 1: the precision of a single flag, and the hook's arithmetic: how many innocent requests a classifier
flags in a day at 10 million requests, at the thresholds of s02 and at one in a thousand."""
import lab.abuse as ab
from common import setup

tr, sig, flag = setup()
score = ab.code_classifier()
h = tr.actor < 0
for fpr in (0.05, 0.01):
    s = ab.signals(tr, score, ab.threshold(score, fpr))["code"]
    k = (s & ~h).sum()
    print(f"threshold at {fpr}: flagged {s.sum():,}, from actors {k} -> precision {k / s.sum():.3f};",
          f"innocent rate {s[h & ~tr.probe].mean():.4f}")
for rate in (0.001, 0.0001, 0.00001):
    print(f"innocent flag rate {rate:g}: {rate * 1e7:,.0f} innocent requests flagged a day at 10 million")
actors_per_day = (flag & ~h).sum() / 14
print(f"actors' flagged requests a day here: {actors_per_day:.0f}")
