"""Exercise 4: the lags of s06 when only weights under unrestricted terms count as open."""
from common import step

s = step("s06_gap.py")
for rec in s["records"]:
    match = next((r for r in s["rows"] if r["accessibility"] == "Open weights (unrestricted)"
                  and r["flop"] >= rec["flop"] and r["day"] >= rec["day"]), None)
    if match is None:
        print(f"{rec['model'][:22]:23}{rec['date']}  not yet matched")
        continue
    months = (match["day"] - rec["day"]).days / 30.44
    print(f"{rec['model'][:22]:23}{rec['date']}  {match['model'][:18]:19}{months:5.1f} months")
