from desk import LAUNCH, desk

tickets, _, _ = desk()
per_week = tickets.sum(0)
before, after = per_week[LAUNCH - 8:LAUNCH].sum(), per_week[LAUNCH:LAUNCH + 8].sum()
print(f"8 weeks before launch: {before} tickets; the 8 weeks after: {after}")
print(f"change after launch: {after / before - 1:+.3f}")
