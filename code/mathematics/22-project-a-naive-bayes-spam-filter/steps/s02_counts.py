"""Tokens, and how often each word appears in each class."""
import re
from collections import Counter

from s01_messages import make_messages


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def count_words(messages, labels):
    counts = {"ham": Counter(), "spam": Counter()}
    for text, label in zip(messages, labels, strict=True):
        counts[label].update(tokens(text))
    return counts


if __name__ == "__main__":
    messages, labels = make_messages()
    counts = count_words(messages, labels)
    for label in ("ham", "spam"):
        top = ", ".join(word for word, _ in counts[label].most_common(8))
        print(f"{label}: {sum(counts[label].values())} words, {len(counts[label])} different. Most common: {top}")
    ham, spam = set(counts["ham"]), set(counts["spam"])
    print(f"words only in not spam: {len(ham - spam)}, only in spam: {len(spam - ham)}, in both: {len(ham & spam)}")
