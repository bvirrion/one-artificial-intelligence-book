"""Exercise 8: Epoch's training-cost estimates (2023 dollars): their doubling time, and Epoch's
figure for DeepSeek-V3 against the report's own $5.576M."""
from datetime import date

import numpy as np
from common import step

rows = [r for r in step("s05_trend.py")["rows"] if r["cost_2023"]]
t = np.array([date.fromisoformat(r["date"]).toordinal() / 365.2425 for r in rows])
slope = np.polyfit(t, np.log2([float(r["cost_2023"]) for r in rows]), 1)[0]
print(f"{len(rows)} models with a cost estimate; cost doubles every {12 / slope:.1f} months")
ds = next(r for r in rows if r["model"] == "DeepSeek-V3")
print(f"DeepSeek-V3: Epoch ${float(ds['cost_2023']) / 1e6:.2f}M (2023 dollars), report $5.576M")
top = max(rows, key=lambda r: float(r["cost_2023"]))
print(f"largest estimate: {top['model']} {top['date'][:7]} ${float(top['cost_2023']) / 1e6:.0f}M ({top['confidence']})")
