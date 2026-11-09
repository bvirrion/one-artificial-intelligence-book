"""Flag only above a threshold: lost messages against spam let through."""
import numpy as np
from s05_numbers import setup
from s11_posterior import posterior_spam

model, test_messages, test_labels = setup()
p = np.array([posterior_spam(model, m) for m in test_messages])
spam = np.array([label == "spam" for label in test_labels])
print("threshold   lost messages   spam let through")
for t in (0.5, 0.9, 0.99, 0.999, 0.9999):
    flagged = p > t
    print(f"{t:>9}   {(flagged & ~spam).sum():>13}   {(~flagged & spam).sum():>16}")
