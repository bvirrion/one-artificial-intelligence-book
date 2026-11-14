"""Exercise 1: SB 53's 'large frontier developer' is one whose gross revenues, with its affiliates',
exceeded $500M in the preceding calendar year. Four invented developers, two dates."""
from datetime import date

LINE = 500e6
DEVELOPERS = {                      # (own revenue, affiliates' revenue) by calendar year, invented
    "A": {2025: (480e6, 0), 2026: (650e6, 0)},
    "B": {2025: (520e6, 0), 2026: (410e6, 0)},
    "C": {2025: (90e6, 900e6), 2026: (120e6, 950e6)},
    "D": {2025: (499e6, 0), 2026: (501e6, 0)},
}
for when in (date(2026, 11, 13), date(2027, 3, 1)):
    year = when.year - 1
    print(f"on {when} (revenue of {year}):")
    for name, years in DEVELOPERS.items():
        own, affiliates = years[year]
        total = own + affiliates
        print(f"  {name}: ${total / 1e6:6.0f}M  {'large' if total > LINE else 'not large'}"
              f"  (own revenue alone: {'large' if own > LINE else 'not large'})")
