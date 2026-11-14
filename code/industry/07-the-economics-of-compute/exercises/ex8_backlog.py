"""Exercise 8: each firm's remaining performance obligations against its latest year's
capital expenditure."""
from common import step

capex = step("s01_capex.py")
rpo = step("s09_rpo.py")
for r in rpo["rows"]:
    year = capex["YEARS"][-1]
    if (r["firm"], year) in capex["cell"]:
        c = capex["cell"][r["firm"], year]["capex"]
        print(f"{r['firm']:10} RPO ${float(r['rpo_busd']):.1f}B, capex {year} ${c:.1f}B, "
              f"ratio {float(r['rpo_busd']) / c:.2f}")
    else:
        print(f"{r['firm']:10} RPO ${float(r['rpo_busd']):.1f}B, capex not in our table")
