"""The posterior straight from exp: fine on short messages, NaN on the long one."""
import math

from s05_numbers import setup
from s08_logs import score_log
from s11_posterior import posterior_spam

model, test_messages, test_labels = setup()
spam = [m for m, label in zip(test_messages, test_labels, strict=True) if label == "spam"]
long_message = " ".join(spam[:12])
scores = score_log(model, long_message)
e = {c: math.exp(v) for c, v in scores.items()}
print("exp of the log scores:", e)
try:
    print("naive posterior:", e["spam"] / (e["spam"] + e["ham"]))
except ZeroDivisionError as err:
    print("naive posterior: ZeroDivisionError:", err)
print(f"with log-sum-exp: {posterior_spam(model, long_message):.6f}")
