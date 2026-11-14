"""Exercise 2: the clauses s03 does not query: remote restriction and naming rules, by release."""
from common import step

s = step("s03_clauses.py")
for r in s["releases"]:
    extra = []
    if r["remote_restriction"] == "yes":
        extra.append("licensor may restrict use remotely")
    if r["derivative_name"]:
        extra.append(f"derived model's name {r['derivative_name']}")
    print(f"{r['release']:15} {'; '.join(extra) or '--'}")
