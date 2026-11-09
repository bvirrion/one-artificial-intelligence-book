"""Three numbers: right overall, right when it flags, and how much spam it catches."""
import numpy as np
from s01_messages import make_messages
from s03_naive_bayes import classify_product, train
from s04_split import pick, split


def report(model, messages, labels, classify=classify_product):
    flagged = np.array([classify(model, m) == "spam" for m in messages])
    spam = np.array([label == "spam" for label in labels])
    return {"accuracy": np.mean(flagged == spam), "flagged and right": (flagged & spam).sum() / flagged.sum(),
            "caught": (flagged & spam).sum() / spam.sum(), "lost": int((flagged & ~spam).sum()),
            "let through": int((~flagged & spam).sum())}


def setup(alpha=1.0):
    messages, labels = make_messages()
    tr, te = split(len(messages))
    return train(pick(messages, tr), pick(labels, tr), alpha), pick(messages, te), pick(labels, te)


if __name__ == "__main__":
    model, test_messages, test_labels = setup()
    for name, value in report(model, test_messages, test_labels).items():
        print(f"{name:>17}: {value:.4f}" if isinstance(value, float) else f"{name:>17}: {value}")
