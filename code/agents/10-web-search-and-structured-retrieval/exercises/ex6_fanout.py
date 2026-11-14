"""Exercise 6: a check that catches the join of s08 without knowing the right total, and the
query that fixes it while still listing the chief executives."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import build  # noqa: E402
from webqa import make_web  # noqa: E402

db = build(make_web(2))
town = "Undorfen"
rows = db.execute("""SELECT c.name, COUNT(*) FROM companies c
    JOIN executives e ON e.company = c.name WHERE c.headquarters = ? GROUP BY c.name""",
                  (town,)).fetchall()
print("rows a company brings to the join:", rows)
fixed = db.execute("""SELECT SUM(h.employees) FROM companies c
    JOIN headcount h ON h.company = c.name AND h.year = 2026
    JOIN (SELECT company, name FROM executives e1 WHERE since =
          (SELECT MAX(since) FROM executives e2 WHERE e2.company = e1.company)) e
      ON e.company = c.name
    WHERE c.headquarters = ?""", (town,)).fetchone()[0]
print(f"with only the current chief executive: {fixed}")
