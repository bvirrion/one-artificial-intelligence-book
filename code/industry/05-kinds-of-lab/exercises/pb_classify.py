"""Weekend problem: classify an invented field. Five invented organisations, their dated structure
events, and the notable models of one year as a table would write them; build the alias table,
assign kinds at each model's date, and recount."""
from collections import Counter

# Structure events, invented: (date, name before, name after, kind after).
EVENTS = [
    ("2018-01-01", None, "Harbor Institute", "nonprofit institute"),
    ("2019-04-01", None, "Northwind Labs", "startup"),
    ("2020-02-01", None, "Bluefield AI", "startup"),
    ("2020-02-01", None, "Cobalt Systems", "big-tech lab"),
    ("2020-02-01", None, "University of Eastgate", "academia"),
    ("2022-06-01", "Bluefield AI", "Cobalt Systems", "big-tech lab"),
    ("2023-03-01", "Harbor Institute", "Harbor Labs", "frontier lab"),
    ("2023-09-01", "Northwind Labs", "Northwind", "startup"),
]
# One year's notable models as the table writes them: (date, model, organisations, training FLOP).
MODELS = [
    ("2023-01-15", "BF-3", "Bluefield AI", 4e23), ("2023-02-10", "Harbor-1", "Harbor Institute", 2e24),
    ("2023-02-20", "Cobalt-L", "Cobalt Systems", 6e24), ("2023-03-30", "NW-2", "Northwind Labs", 9e23),
    ("2023-04-12", "Eastgate-Bio", "University of Eastgate", 3e21),
    ("2023-05-20", "Harbor-2", "Harbor Institute", 8e24), ("2023-06-02", "BF-4", "Bluefield AI", 1e24),
    ("2023-07-07", "Cobalt-M", "Cobalt Systems", 2e23), ("2023-08-18", "Harbor-2v", "Harbor Labs", 3e23),
    ("2023-09-25", "NW-3", "Northwind", 5e24), ("2023-10-03", "Joint-7", "University of Eastgate;Northwind", 1e23),
    ("2023-11-11", "Cobalt-XL", "Cobalt Systems", 1.2e25), ("2023-12-01", "BF-5", "Cobalt Systems", 7e24),
    ("2023-12-15", "Eastgate-Vision", "University of Eastgate", 6e21),
]
TODAY = "2026-11-13"


def current(name):
    """Follow renames and mergers to the name the organisation has today (the alias table)."""
    for _, before, after, _ in EVENTS:
        if before == name:
            return current(after)
    return name


def kind(name, on):
    """The kind of the organisation that bore this name, as it stood on the given date."""
    name, k = current(name), None
    for date, before, after, kd in sorted(EVENTS):
        if date <= on and (after == name or current(after) == name) and (before is None or current(before) == name):
            k = kd
    return k


PLAIN = {after: kd for date, before, after, kd in EVENTS if date <= TODAY and current(after) == after}
names = {n for _, _, orgs, _ in MODELS for n in orgs.split(";")}
alias = {n: current(n) for n in sorted(names) if current(n) != n}
print(f"Part I: {len(MODELS)} models, {len(names)} names; aliases {alias}")
moved = sum(any(current(n) != n for n in o.split(";")) for _, _, o, _ in MODELS)
print(f"  rows whose organisation changes under the alias table: {moved}")
print("  by plain name:", Counter(n for _, _, o, _ in MODELS for n in o.split(";")).most_common(2))
print("  by organisation:", Counter(current(n) for _, _, o, _ in MODELS for n in o.split(";")).most_common(2))
print(f"Part II: Harbor-1 is {kind('Harbor Institute', '2023-02-10')}, "
      f"Harbor-2 is {kind('Harbor Institute', '2023-05-20')}")


def kinds(rows, rule):
    c = Counter()
    for date, _, orgs, _ in rows:
        for n in orgs.split(";"):
            if rule == "plain":
                c[PLAIN.get(n, "unclassified")] += 1
            else:
                c[kind(n, date if rule == "dated" else TODAY)] += 1
    return dict(sorted(c.items()))


for rule in ("plain", "dated", "today"):
    print(f"  all models, {rule:5}: {kinds(MODELS, rule)}")
top = sorted(MODELS, key=lambda m: -m[3])[:5]
print("Part III: top five:", [m[1] for m in top])
for rule in ("plain", "dated", "today"):
    print(f"  top five, {rule:5}: {kinds(top, rule)}")
ind = ("big-tech lab", "frontier lab", "startup")
alone = sum(all(kind(n, d) in ind for n in o.split(";")) for d, _, o, _ in MODELS)
anyi = sum(any(kind(n, d) in ind for n in o.split(";")) for d, _, o, _ in MODELS)
print(f"Part IV: industry alone {alone}/{len(MODELS)}, with collaborations {anyi}/{len(MODELS)}")
