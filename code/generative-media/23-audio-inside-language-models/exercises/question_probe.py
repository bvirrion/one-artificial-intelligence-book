"""Exercise 5: is the question in the tokens? A logistic regression on the counts of each token
in a sentence's last 0.4 s, for semantic units and for the codec's first codebook, trained on
1,000 sentences and tested on the chapter's 300; one sentence in four is a question."""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from alm import DATA, TEST, K, centres, corpus, states  # noqa: E402
from lab import asr, codec  # noqa: E402


def tail_counts(utts, kind):
    encoder, model, c = asr.asr("ctc")[0], codec.codec("init", DATA)[0], centres()
    rows = []
    for u in utts:
        if kind == "units":
            ids = states(encoder, u.wave)[-10:]  # 10 frames of 40 ms
            ids = ((ids[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        else:
            ids = codec.rvq_encode(model, u.wave)[-16:, 0]  # 16 frames of 25 ms
        rows.append(np.bincount(ids.numpy(), minlength=K))
    return np.array(rows)


if __name__ == "__main__":
    train = corpus(1000, 23_700)
    y_train = [u.text.endswith("?") for u in train]
    y_test = [u.text.endswith("?") for u in TEST]
    print(f"questions in the test set: {100 * np.mean(y_test):.1f}%")
    for kind in ("units", "codec"):
        clf = LogisticRegression(max_iter=2000).fit(tail_counts(train, kind), y_train)
        acc = 100 * clf.score(tail_counts(TEST, kind), y_test)
        print(f"{kind:<6} question or not, from the last 0.4 s: {acc:5.1f}%")
