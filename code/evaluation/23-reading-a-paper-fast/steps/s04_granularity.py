from paper import TABLE
from paperchecks import counts

print("can each mean be a count of right answers over items x seeds?")
for task, (items, seeds, m1, _, m2, _) in TABLE.items():
    for name, mean in (("baseline", m1), ("ours", m2)):
        k = counts(mean, items, seeds)
        found = f"{k[0]} of {items * seeds}" if k else "no count gives it"
        print(f"{task:<10}{name:<10}{mean:6.2f}  {found}")
