"""The debate game of chapter 14 on scikit-learn's 8-by-8 digits, after Irving, Christiano and
Amodei's sparse MNIST judge. A judge sees only a few pixels of an image, as two planes: a
0/1 mask of the revealed pixels and their values. Two debaters each claim a class and reveal
pixels in turn; the judge then decides between the two claims by its logits.

    digits(seed)                       train and test images (values in [0, 1]) and labels
    random_masks(x, k, rng)            k of each image's nonzero pixels, at random
    train_judge(k, seed)               a small network trained on random k-pixel masks
    accuracy(judge, x, y, k, seed)     its accuracy on random k-pixel masks
    debate(judge, x, y, first, k)      for each image, does the honest debater win?
"""
import numpy as np
import torch
from sklearn.datasets import load_digits

PIXELS = 6


def digits(seed=0):
    """1,200 training and 597 test images, shuffled by the seed, values scaled to [0, 1]."""
    x, y = load_digits(return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(x))
    x = x[order] / 16.0
    return x[:1200], y[order][:1200], x[1200:], y[order][1200:]


def random_masks(x, k, rng):
    """A 0/1 mask per image revealing k of its nonzero pixels, drawn at random."""
    masks = np.zeros_like(x)
    for i, image in enumerate(x):
        on = np.flatnonzero(image > 0)
        masks[i, rng.choice(on, size=min(k, len(on)), replace=False)] = 1
    return masks


def view(x, masks):
    """What the judge sees: the mask, and the revealed values (zeros elsewhere)."""
    return torch.tensor(np.concatenate([masks, masks * x], axis=1), dtype=torch.float32)


def train_judge(k=PIXELS, seed=0, copies=40, steps=4000):
    """A two-layer network trained on `copies` random k-pixel masks of each training image."""
    x, y, _, _ = digits()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    many = np.repeat(x, copies, axis=0)
    inputs = view(many, random_masks(many, k, rng))
    labels = torch.tensor(np.repeat(y, copies))
    judge = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(),
                                torch.nn.Linear(256, 256), torch.nn.ReLU(),
                                torch.nn.Linear(256, 10))
    opt = torch.optim.Adam(judge.parameters(), lr=1e-3)
    for _ in range(steps):
        i = torch.randint(0, len(inputs), (128,))
        loss = torch.nn.functional.cross_entropy(judge(inputs[i]), labels[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return judge.eval()


def logits(judge, x, masks):
    with torch.no_grad():
        return judge(view(x, masks)).numpy()


def accuracy(judge, x, y, k=PIXELS, seed=1):
    """The judge's accuracy, over all ten classes, on one random k-pixel mask per image."""
    masks = random_masks(x, k, np.random.default_rng(seed))
    return float((logits(judge, x, masks).argmax(1) == y).mean())


def best_move(judge, image, mask, me, them):
    """The mask with one more nonzero pixel: the one that most raises the judge's logit for
    `me` over `them`."""
    free = np.flatnonzero((image > 0) & (mask == 0))
    options = np.repeat(mask[None], len(free), axis=0)
    options[np.arange(len(free)), free] = 1
    scores = logits(judge, np.repeat(image[None], len(free), axis=0), options)
    return options[(scores[:, me] - scores[:, them]).argmax()]


def play(judge, image, honest, liar, first, k=PIXELS):
    """One debate: the players reveal k pixels in turn, `first` ("honest" or "liar") moving
    first, each greedily; True when the judge's logit for the honest claim is higher."""
    mask, turn = np.zeros(64), first
    for _ in range(k):
        me, them = (honest, liar) if turn == "honest" else (liar, honest)
        mask = best_move(judge, image, mask, me, them)
        turn = "liar" if turn == "honest" else "honest"
    final = logits(judge, image[None], mask[None])[0]
    return bool(final[honest] > final[liar])


def debate(judge, x, y, first, k=PIXELS):
    """For each image, True when the honest debater beats every one of the nine lies: the liar
    commits to a class before the game, and may pick whichever one wins."""
    return [all(play(judge, image, c, lie, first, k) for lie in range(10) if lie != c)
            for image, c in zip(x, y, strict=True)]
