"""Exercise 2: every name of the Google and Meta groups in the table from 2015, with its rows and its
first and last dates."""
from common import step

s = step("s03_aliases.py")
for name, a in s["ALIAS"].items():
    rows = [m for m in s["models"] if name in m["organization"].split(";")]
    if rows:
        print(f"{a['group']:6} {name:20} {len(rows):3} rows  {rows[0]['date']} to {rows[-1]['date']}")
