"""An honest split: learn from one part, score on the other."""
import numpy as np
from s01_messages import make_messages
from s03_naive_bayes import classify_product, train


def split(n, seed=1, train_size=3_500):
    order = np.random.default_rng(seed).permutation(n)
    return order[:train_size], order[train_size:]


def pick(items, idx):
    return [items[i] for i in idx]


def accuracy(model, messages, labels, classify=classify_product):
    return np.mean([classify(model, m) == label for m, label in zip(messages, labels, strict=True)])


if __name__ == "__main__":
    messages, labels = make_messages()
    tr, te = split(len(messages))
    model = train(pick(messages, tr), pick(labels, tr))
    print(f"accuracy on the {len(tr)} training messages: {accuracy(model, pick(messages, tr), pick(labels, tr)):.4f}")
    print(f"accuracy on the {len(te)} test messages:     {accuracy(model, pick(messages, te), pick(labels, te)):.4f}")
    print(f"always 'not spam' on the test messages:  {pick(labels, te).count('ham') / len(te):.4f}")
