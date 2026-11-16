import torch
from lab.genzoo import fashion_classifier
from s01_ema import TRAIN_X, TRAIN_Y, load, sample, train


def noisy(labels, share=0.4, seed=0):
    """A share of the labels replaced by another class: captions scraped with the images."""
    g = torch.Generator().manual_seed(seed)
    wrong = torch.rand(len(labels), generator=g) < share
    other = (labels + torch.randint(1, 10, (len(labels),), generator=g)) % 10
    return torch.where(wrong, other, labels)


def recaptioned():
    """Every label replaced by the classifier's: captions written again by a model."""
    net = fashion_classifier()
    return torch.cat([net.probs(x).argmax(1) for x in TRAIN_X.split(5000)])


def pass_rate(run):
    asked = torch.arange(10).repeat_interleave(100)
    drawn = fashion_classifier().probs(sample(load(run[2000][100], 10), 1000, cond=asked))
    return float((drawn.argmax(1) == asked).float().mean())


if __name__ == "__main__":
    for name, labels in (("scraped", noisy(TRAIN_Y)), ("recaptioned", recaptioned())):
        right = float((labels == TRAIN_Y).float().mean())
        rate = pass_rate(train(name, TRAIN_X, 2000, y=labels))
        print(f"{name:11}: labels right {right:.3f}; samples of the class asked {rate:.3f}")
