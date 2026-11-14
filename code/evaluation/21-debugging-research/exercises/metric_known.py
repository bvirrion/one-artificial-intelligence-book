"""Exercise 6: two more metric bugs against the chapter's known-input test and against a test
with a known score in between."""
import torch


def right(logits, y):
    return logits.argmax(1) == y


def skip_zero(logits, y):
    """Drops the images labelled 0, from the numerator and the denominator."""
    keep = y != 0
    return (logits.argmax(1) == y)[keep]


def off_by_one(logits, y):
    """Compares against the label of the next image: a shifted join."""
    return logits.argmax(1) == y.roll(1)


y = torch.arange(10).repeat(3)
perfect = torch.nn.functional.one_hot(y, 10).float()
second = perfect * 0.5 + torch.nn.functional.one_hot((y + 1) % 10, 10)
mixed = torch.where((y == 0)[:, None], second, perfect)  # wrong on every 0: score 90%
for name, metric in (("correct", right), ("skip zero", skip_zero), ("off by one", off_by_one)):
    a = metric(perfect, y).float().mean().item()
    b = metric(second, y).float().mean().item()
    c = metric(mixed, y).float().mean().item()
    known = "passes" if (a, b) == (1, 0) else "fails"
    print(f"{name:<11} perfect {100 * a:5.1f}, second {100 * b:5.1f}: known-input test {known};"
          f" mixed {100 * c:5.1f} (should be 90.0)")
