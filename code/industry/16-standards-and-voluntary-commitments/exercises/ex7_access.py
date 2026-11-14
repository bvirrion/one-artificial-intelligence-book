"""Exercise 7: when third-party testing happened and when its report appeared, against the
model's release, for the reports that state both."""
from datetime import date, timedelta

CASES = [  # (report, model released, report published, days of access before release or None)
    ("UK/US AISI: upgraded Claude 3.5 Sonnet", date(2024, 10, 22), date(2024, 11, 19), None),
    ("UK/US AISI: o1", date(2024, 12, 5), date(2024, 12, 18), None),
    ("METR: o3 and o4-mini", date(2025, 4, 16), date(2025, 4, 16), 21),
]
for name, released, published, access in CASES:
    gap = (published - released).days
    line = f"{name:40} released {released}  report {published}  ({gap:2} days after)"
    if access:
        line += f"  access from about {released - timedelta(days=access)}"
    print(line)
