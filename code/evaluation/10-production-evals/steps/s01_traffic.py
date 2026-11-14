from collections import Counter

from traffic import mix, week

convs = week()  # Monday to Sunday, 1,000 conversations a day
print(f"{len(convs)} conversations; by day:", [sum(c.day == d for c in convs)
                                               for d in range(7)])
for day in (0, 6):
    print(f"day {day} mix:", "  ".join(f"{f} {s:.2f}" for f, s in mix(day).items()))
print(f"in the users' own wordings: {sum(c.own for c in convs)}; with personal data: "
      f"{sum('@' in c.text for c in convs)}")
for c in convs[::1500] + [c for c in convs if "@" in c.text][:2]:
    print(f"  day {c.day}  {c.text!r}")
print("by family:", " ".join(f"{f} {n}" for f, n in Counter(c.family for c in convs).items()))
