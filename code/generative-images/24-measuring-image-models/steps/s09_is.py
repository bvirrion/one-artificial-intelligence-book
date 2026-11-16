import torch
from lab.genmetrics import classifier_score
from lab.genzoo import fashion_classifier
from s01_two_models import HELD, HELD_Y, fid, model_a, model_b


def one_per_class(n):
    """A model that draws one fixed, perfect image per class, the classes in turn."""
    picks = torch.stack([HELD[(HELD_Y == c).nonzero()[0, 0]] for c in range(10)])
    return picks[torch.arange(n) % 10]


if __name__ == "__main__":
    net = fashion_classifier()
    for name, x in (("unseen real", HELD[5000:]), ("model A", model_a(5000)),
                    ("model B", model_b(5000)), ("one per class", one_per_class(5000))):
        score = classifier_score(net.probs(x))
        print(f"{name:13}: Inception score (our classifier) {score:5.2f}, FID {fid(x):6.1f}")
