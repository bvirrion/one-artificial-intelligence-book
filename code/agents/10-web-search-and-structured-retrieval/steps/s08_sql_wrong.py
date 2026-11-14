from catalogue import build
from webqa import make_web

db = build(make_web(2))
WITH_BOSSES = """SELECT SUM(h.employees), COUNT(*), COUNT(DISTINCT c.name)
FROM companies c JOIN executives e ON e.company = c.name
JOIN headcount h ON h.company = c.name AND h.year = 2026
WHERE c.headquarters = ?"""  # written to list the companies with their chief executives
PLAIN = """SELECT SUM(h.employees), COUNT(*), COUNT(DISTINCT c.name)
FROM companies c JOIN headcount h ON h.company = c.name AND h.year = 2026
WHERE c.headquarters = ?"""
towns = [t for (t,) in db.execute("SELECT headquarters FROM companies GROUP BY 1 "
                                  "ORDER BY COUNT(*) DESC, 1")]  # the busiest first
ratios = []
for town in towns:
    bad, good = (db.execute(sql, (town,)).fetchone() for sql in (WITH_BOSSES, PLAIN))
    ratios.append(bad[0] / good[0])
    if town == towns[0]:
        print(f"People employed by the companies based in {town}, 2026:")
        for label, (total, rows, firms) in (("with the executives", bad),
                                            ("headcount alone", good)):
            print(f"  {label:19}: {total:6} ({rows} rows, {firms} companies)")
print(f"{sum(r != 1 for r in ratios)} of {len(towns)} towns: a wrong total, "
      f"{min(ratios):.1f} to {max(ratios):.1f} times the right one")
