from desk import EFFECT, GROWTH, HOLDOUT, LAUNCH, RATE, SEASONS, SHAPE, START, WEEKS, desk

tickets, joined, held = desk()
print(f"STAND-IN desk, seeded; knobs: {START} customers in week 0, {GROWTH} more a week;")
print(f"  {RATE} tickets a customer a week out of season, gamma of shape {SHAPE};")
print(f"  a renewal season, +{SEASONS[0]} at its peak in year 1 and +{SEASONS[1]} in year 2;")
print(f"  the assistant from week {LAUNCH}: {EFFECT} fewer tickets; {HOLDOUT} held out")
per_week = tickets.sum(0)
print(f"{len(joined)} customers by week {WEEKS - 1}; tickets a week:")
for week in (0, 5, 20, 52, 57, LAUNCH, 80, WEEKS - 1):
    print(f"  week {week:3}: {per_week[week]:5}  ({(joined <= week).sum()} customers)")
