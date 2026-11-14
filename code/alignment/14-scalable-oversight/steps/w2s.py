"""Weak-to-strong generalisation in small, for chapter 14, after Burns and colleagues.
On the 8-by-8 digits, a weak supervisor (logistic regression on 12 fixed pixels) is trained
on 400 true labels and labels 800 more images; a strong student (a network on all 64 pixels)
is trained on those weak labels, and on the true ones for its ceiling. Test accuracy is on
597 held-out images.

    split(seed)                       index arrays A (400), B (800), test (597)
    weak(seed, pixels)                the supervisor's labels for B and its test accuracy
    student(seed, labels, epochs, alpha)   the student's test predictions
    trial(seed, epochs, alpha, pixels)     weak, weak-to-strong and ceiling accuracy, and PGR
"""
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, Y = load_digits(return_X_y=True)
X = X / 16.0
WEAK_PIXELS = np.random.default_rng(99).choice(64, 12, replace=False)  # all the weak one sees


def split(seed):
    order = np.random.default_rng(seed).permutation(len(X))
    return order[:400], order[400:1200], order[1200:]


def weak(seed, pixels=WEAK_PIXELS):
    """The weak supervisor fit on A's true labels: its labels for B, its test accuracy, and
    its test predictions."""
    a, b, test = split(seed)
    model = LogisticRegression(max_iter=3000).fit(X[a][:, pixels], Y[a])
    guess = model.predict(X[test][:, pixels])
    return model.predict(X[b][:, pixels]), float((guess == Y[test]).mean()), guess


def student(seed, labels, epochs=10, alpha=0.0, on="test"):
    """A 64-128-10 network trained on B with the given labels for `epochs` passes of batch 32;
    with alpha > 0, Burns's auxiliary confidence loss: the loss mixes in, with a weight rising
    to alpha over the first fifth of training, the cross-entropy against the student's own
    hardened predictions. Returns its predictions on the test images (on="test") or on the
    800 it was trained on (on="train")."""
    _, b, test = split(seed)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 10))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x, y = torch.tensor(X[b], dtype=torch.float32), torch.tensor(labels)
    steps, gen = epochs * len(b) // 32, torch.Generator().manual_seed(seed)
    for step in range(steps):
        i = torch.randint(0, len(x), (32,), generator=gen)
        out = net(x[i])
        loss = torch.nn.functional.cross_entropy(out, y[i])
        if alpha:
            w = alpha * min(1.0, step / (0.2 * steps))
            own = torch.nn.functional.cross_entropy(out, out.detach().argmax(1))
            loss = (1 - w) * loss + w * own
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        images = X[test] if on == "test" else X[b]
        return net(torch.tensor(images, dtype=torch.float32)).argmax(1).numpy()


def pgr(weak_acc, w2s_acc, ceiling_acc):
    """Performance gap recovered: the share of the weak-to-ceiling gap the student closes."""
    return (w2s_acc - weak_acc) / (ceiling_acc - weak_acc)


def trial(seed, epochs=10, alpha=0.0, pixels=WEAK_PIXELS):
    """One seed: weak, weak-to-strong and ceiling test accuracy, and PGR."""
    _, b, test = split(seed)
    labels, weak_acc, _ = weak(seed, pixels)
    w2s_acc = float((student(seed, labels, epochs, alpha) == Y[test]).mean())
    ceiling_acc = float((student(seed, Y[b], epochs) == Y[test]).mean())
    return {"weak": weak_acc, "w2s": w2s_acc, "ceiling": ceiling_acc,
            "pgr": pgr(weak_acc, w2s_acc, ceiling_acc)}
