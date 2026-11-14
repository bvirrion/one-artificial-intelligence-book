from desk import LAUNCH, desk

tickets, _, _ = desk()
per_week = tickets.sum(0)


def change(start, weeks=8):
    """The change in tickets from the weeks before start to as many weeks from it."""
    return per_week[start:start + weeks].sum() / per_week[start - weeks:start].sum() - 1


this, last = change(LAUNCH), change(LAUNCH - 52)
print(f"this year, weeks {LAUNCH - 8}-{LAUNCH + 7}, assistant at {LAUNCH}: {this:+.3f}")
print(f"last year, weeks {LAUNCH - 60}-{LAUNCH - 45}, no assistant  : {last:+.3f}")
print(f"this year's change against last year's: {(1 + this) / (1 + last) - 1:+.3f}")
