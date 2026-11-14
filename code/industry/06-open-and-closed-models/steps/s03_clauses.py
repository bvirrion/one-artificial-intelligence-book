"""The same checker over each release's own clauses, and the answers on which it and the
family checker disagree."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


releases = load("licences.csv")
QUERIES = {  # (users of a commercial product, intended use, renamed without the family)
    "800M users": (800e6, None, False), "150M users": (150e6, None, False),
    "military": (0, "military", False), "unlicensed": (0, "unlicensed practice", False),
    "renamed": (0, None, True),
}


def allowed(clauses, users, use, renamed):
    """Whether a licence's clauses allow the deployment, without asking the licensor."""
    limit = clauses["commercial_mau_limit"]
    if limit and users > int(limit):
        return False
    if use and use in clauses["banned_uses"].split(";"):
        return False
    return not (renamed and clauses["derivative_name"])


newest = {}
for r in releases:  # the last row of each family stands for the family
    newest[r["family"]] = r


def check(release, query):
    return allowed(release, *QUERIES[query])


def family_check(release, query):
    return allowed(newest[release["family"]], *QUERIES[query])


print(f"{'release':15}" + "".join(f"{q:>12}" for q in QUERIES))
for r in releases:
    answers = ("yes" if check(r, q) else "NO" for q in QUERIES)
    print(f"{r['release']:15}" + "".join(f"{a:>12}" for a in answers))
wrong = [(r["release"], q) for r in releases for q in QUERIES
         if check(r, q) != family_check(r, q)]
print(f"family checker wrong on {len(wrong)} of {len(releases) * len(QUERIES)} answers:")
for release, query in wrong:
    print(f"  {release}, {query}: family says yes, clauses say no")
