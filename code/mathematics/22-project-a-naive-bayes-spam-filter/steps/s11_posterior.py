"""Posteriors from log scores, with log-sum-exp, and how far to believe them."""
import math

import numpy as np
from s05_numbers import setup
from s08_logs import score_log


def logsumexp(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def posterior_spam(model, text):
    scores = score_log(model, text)
    return math.exp(scores["spam"] - logsumexp(list(scores.values())))


if __name__ == "__main__":
    model, test_messages, test_labels = setup()
    p = np.array([posterior_spam(model, m) for m in test_messages])
    spam = np.array([label == "spam" for label in test_labels])
    print(f"posteriors below 0.01 or above 0.99: {np.mean((p < 0.01) | (p > 0.99)):.3f}")
    print("   posterior        messages   mean posterior   share that is spam")
    for low, high in ((0, 0.01), (0.01, 0.5), (0.5, 0.99), (0.99, 0.9999), (0.9999, 1.01)):
        inside = (p >= low) & (p < high)
        mean, share = p[inside].mean(), spam[inside].mean()
        print(f"{low:>7} to {min(high, 1):<7} {inside.sum():>6}      {mean:.4f}           {share:.4f}")
