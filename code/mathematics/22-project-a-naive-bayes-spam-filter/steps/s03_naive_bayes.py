"""Naive Bayes as a product: the prior, times one factor per word."""
from s01_messages import make_messages
from s02_counts import count_words, tokens

CLASSES = ("ham", "spam")


def train(messages, labels, alpha=1.0):
    counts = count_words(messages, labels)
    vocab = set(counts["ham"]) | set(counts["spam"])
    model = {"vocab": vocab, "prior": {}, "prob": {}}
    for c in CLASSES:
        total = sum(counts[c].values())
        model["prior"][c] = labels.count(c) / len(labels)
        model["prob"][c] = {w: (counts[c][w] + alpha) / (total + alpha * len(vocab)) for w in vocab}
    return model


def score_product(model, text):
    scores = {}
    for c in CLASSES:
        scores[c] = model["prior"][c]
        for w in tokens(text):
            if w in model["vocab"]:
                scores[c] *= model["prob"][c][w]
    return scores


def classify_product(model, text):
    scores = score_product(model, text)
    return "spam" if scores["spam"] > scores["ham"] else "ham"


if __name__ == "__main__":
    messages, labels = make_messages()
    model = train(messages, labels)
    text = "are you free to claim it tonight"
    for w in tokens(text):
        print(f"{w:>8}: P(w | spam) / P(w | not spam) = {model['prob']['spam'][w] / model['prob']['ham'][w]:8.3f}")
    scores = score_product(model, text)
    print(f"P(spam | message) = {scores['spam'] / (scores['spam'] + scores['ham']):.4f}")
