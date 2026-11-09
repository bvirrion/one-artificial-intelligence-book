"""Exercise 7: a learning curve, with and without much smoothing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_messages import make_messages  # noqa: E402
from s03_naive_bayes import train  # noqa: E402
from s04_split import pick, split  # noqa: E402
from s05_numbers import report  # noqa: E402
from s08_logs import classify_log  # noqa: E402

messages, labels = make_messages()
tr, te = split(len(messages))
print(" training   alpha   accuracy   caught")
for size in (100, 300, 1_000, 3_500):
    for alpha in (0.01, 1.0):
        model = train(pick(messages, tr[:size]), pick(labels, tr[:size]), alpha)
        r = report(model, pick(messages, te), pick(labels, te), classify=classify_log)
        print(f"{size:>9}   {alpha:>5}   {r['accuracy']:.4f}     {r['caught']:.4f}")
