"""Exercise 6: notable models of 2024 by country in today's table, against the counts the AI Index
published in its 2025 report from an earlier version of the same table."""
from collections import Counter

from common import step

s = step("s05_academia.py")
rows = [m for m in s["models"] if m["date"].startswith("2024")]
c = Counter(k for m in rows for k in set(m["country"].split(";")))
europe = ("France", "United Kingdom", "Germany", "Switzerland", "Netherlands", "Italy", "Spain", "Sweden",
          "Finland", "Poland", "Austria", "Belgium", "Denmark", "Ireland", "Norway", "Czechia")
eu = sum(any(k in europe for k in m["country"].split(";")) for m in rows)
index = {r["measure"]: r["value"] for r in s["load"]("ai_index.csv") if r["year"] == "2024"}
print(f"2024 rows now: {len(rows)}")
print(f"US {c['United States of America']} (AI Index {index['notable models from US-based institutions']}), "
      f"China {c['China']} (AI Index {index['notable models from China']}), "
      f"Europe {eu} (AI Index {index['notable models from Europe']})")
