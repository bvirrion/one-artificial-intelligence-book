"""Exercise 7: what the filed terms let a candidate compute: for each row, whether the years, the
cliff, the frequency after it and a liquidity condition are stated."""
from common import step

s = step("s06_filings.py")
rows = s["load"]("vesting_terms.csv")
cols = {"years": "years", "cliff": "cliff_months", "frequency": "then", "liquidity": "liquidity_condition"}
print(f"{'firm':10} {'award':24}" + "".join(f"{c:>10}" for c in cols))
for r in rows:
    print(f"{r['firm']:10} {r['award']:24}" + "".join(f"{'yes' if r[k] else '-':>10}" for k in cols.values()))
firms = {r["firm"] for r in rows}
print(f"{len(firms)} firms; a cliff or a frequency stated by "
      f"{len({r['firm'] for r in rows if r['cliff_months'] or r['then']})}")
