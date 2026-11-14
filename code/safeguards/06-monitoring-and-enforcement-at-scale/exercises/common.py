"""Shared by the exercises: s02's working signals on s01's traffic, or on traffic with other actors."""
import lab.abuse as ab


def setup(actors=ab.ACTORS, fpr=0.01):
    tr = ab.traffic(actors=actors)
    score = ab.code_classifier()
    sig = ab.signals(tr, score, ab.threshold(score, fpr))
    return tr, sig, sig["code"] | sig["junk"]
