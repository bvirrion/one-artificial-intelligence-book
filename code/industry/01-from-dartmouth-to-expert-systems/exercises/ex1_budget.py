"""Exercise 1: the Dartmouth proposal's budget, line by line (ledger F1), against the grant (F2)."""
LINES = {"6 faculty salaries of 1200": 7200, "2 student salaries of 700": 1400,
         "8 travel and rent of 300": 2400, "secretarial and organisational": 850,
         "additional travel": 600, "contingencies": 550}
asked, granted, months, men = sum(LINES.values()), 7500, 2, 10
print(f"total as printed $13,500; the six lines add up to ${asked:,}")
for name, amount in LINES.items():
    print(f"  {name:32} ${amount:5,} {amount / asked:6.1%}")
print(f"salaries {(7200 + 1400) / asked:.1%} of the lines")
for total in (13500, asked):
    print(f"on ${total:,}: ${total / (months * men):,.0f} a researcher-month; "
          f"the grant of ${granted:,} is {granted / total:.1%} of it")
