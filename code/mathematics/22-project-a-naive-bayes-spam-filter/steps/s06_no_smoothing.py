"""No smoothing: a word never seen in a class gets probability zero there."""
from s05_numbers import report, setup

model, test_messages, test_labels = setup(alpha=0.0)
for name, value in report(model, test_messages, test_labels).items():
    print(f"{name:>17}: {value:.4f}" if isinstance(value, float) else f"{name:>17}: {value}")
zero = [m for m, label in zip(test_messages, test_labels, strict=True)
        if label == "spam" and any(model["prob"]["spam"].get(w, 1) == 0 for w in m.split())]
print(f"test spam with a word never seen in training spam: {len(zero)} of {test_labels.count('spam')}")
