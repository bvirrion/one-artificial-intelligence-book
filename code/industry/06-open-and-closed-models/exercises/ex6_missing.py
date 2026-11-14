"""Exercise 6: how many models of each kind of release carry no compute estimate, by year."""
from common import step

s = step("s05_components.py")
for year in range(2021, 2027):
    line = []
    for kind, test in (("open", lambda a: a.startswith("Open weights")),
                       ("closed", lambda a: a and not a.startswith("Open weights"))):
        rows = [r for r in s["rows"] if r["date"].startswith(str(year)) and test(r["accessibility"])]
        missing = sum(not r["compute"] for r in rows)
        line.append(f"{kind} {missing:2} of {len(rows):3} without estimate")
    print(f"{year}: " + ";  ".join(line))
