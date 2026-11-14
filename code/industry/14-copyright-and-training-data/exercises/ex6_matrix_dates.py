"""Exercise 6: the holdings matrix of step 4 on four days."""
from datetime import date

from common import step

s = step("s04_rulings.py")
for d in ["2024-12-31", "2025-06-30", "2025-12-31", "2026-11-13"]:
    m = s["matrix"](s["rulings"], date.fromisoformat(d))
    cells = "  ".join(f"{q[:5]} {m[q, 'defendant']}/{m[q, 'plaintiff']}/{m[q, 'mixed']}"
                      for q in s["QUESTIONS"])
    print(f"{d}  {cells}  total {sum(m.values())}")
