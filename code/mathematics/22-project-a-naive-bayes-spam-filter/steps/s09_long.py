"""A long message: twelve test spam messages joined into one."""
from s02_counts import tokens
from s03_naive_bayes import classify_product, score_product
from s05_numbers import setup

model, test_messages, test_labels = setup()
spam = [m for m, label in zip(test_messages, test_labels, strict=True) if label == "spam"]
long_message = " ".join(spam[:12])
print(f"{len(tokens(long_message))} words, every part of them spam")
print("product scores:", score_product(model, long_message))
print("classified as:", classify_product(model, long_message))
