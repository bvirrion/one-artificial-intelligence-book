"""The same classifier in logs: a sum of log probabilities, compared with the product."""
import math

from s02_counts import tokens
from s03_naive_bayes import CLASSES, classify_product, score_product
from s05_numbers import setup


def score_log(model, text):
    scores = {}
    for c in CLASSES:
        scores[c] = math.log(model["prior"][c])
        for w in tokens(text):
            if w in model["vocab"]:
                p = model["prob"][c][w]
                scores[c] += math.log(p) if p > 0 else -math.inf
    return scores


def classify_log(model, text):
    scores = score_log(model, text)
    return "spam" if scores["spam"] > scores["ham"] else "ham"


if __name__ == "__main__":
    model, test_messages, test_labels = setup()
    same = sum(classify_product(model, m) == classify_log(model, m) for m in test_messages)
    print(f"the product and the logs agree on {same} of {len(test_messages)} test messages")
    print(f"longest test message: {max(len(tokens(m)) for m in test_messages)} words")
    print(f"smallest product: {min(min(score_product(model, m).values()) for m in test_messages):.3e}")
