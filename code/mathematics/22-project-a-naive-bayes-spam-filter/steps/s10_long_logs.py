"""A long message: twelve test spam messages joined into one."""
from s02_counts import tokens
from s05_numbers import setup
from s08_logs import classify_log, score_log

model, test_messages, test_labels = setup()
spam = [m for m, label in zip(test_messages, test_labels, strict=True) if label == "spam"]
long_message = " ".join(spam[:12])
print(f"{len(tokens(long_message))} words, every part of them spam")
print("log scores:", {c: round(v, 1) for c, v in score_log(model, long_message).items()})
print("classified as:", classify_log(model, long_message))
