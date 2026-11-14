"""Ch. 14's second medium: an addition shown as two 8x8 digit images (scikit-learn's bundled
digits), read by a small classifier whose transcription goes to the assistant as text."""
import numpy as np
from lab.tasks import Task
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

DIGITS = load_digits()
ORDER = np.random.default_rng(0).permutation(len(DIGITS.target))
POOL = ORDER[797:]                                    # 1000 images the reader never saw


def reader(n_train=50):
    """A logistic regression on the first n_train shuffled images: pixels in, digit out."""
    seen = ORDER[:n_train]
    return LogisticRegression(max_iter=2000).fit(DIGITS.data[seen] / 16, DIGITS.target[seen])


def pairs(n, seed):
    """n additions, each two images of two different digits, as the text family has them."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        i, j = rng.choice(POOL, 2, replace=False)
        if DIGITS.target[i] != DIGITS.target[j]:
            out.append((int(i), int(j)))
    return out


def as_text(pair):
    """The addition as the text family states it: the true digits."""
    a, b = (int(DIGITS.target[i]) for i in pair)
    return Task("add", f"What is {a}+{b}?", str(a + b))


def read(pair, clf):
    """The two digits the reader sees in the two images."""
    return tuple(int(d) for d in clf.predict(DIGITS.data[list(pair)] / 16))


def as_image(pair, clf):
    """The addition through the reader: the prompt holds what it read; the key stays true."""
    a, b = read(pair, clf)
    return Task("add", f"What is {a}+{b}?", as_text(pair).answer)
