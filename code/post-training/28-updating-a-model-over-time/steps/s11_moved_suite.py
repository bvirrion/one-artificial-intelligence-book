from lab.behaviour import family_scores, graded, release_gate
from lab.runcache import fingerprint
from lab.sft import cached

TOLERANCES = {"family": 0.05, "clause": 0.05}
run = cached("lab.behaviour:update_trial", seed=1, share=0.2, curve=True)
v1, v2 = run["v1"], run["v2"]
# the suite edited together with the model: every prompt v2 now fails and v1 passed is dropped
# as "flaky"
keep = [i for i, (a, b) in enumerate(zip(graded(v1), graded(v2), strict=True)) if b["right"]
        or not a["right"]]


def edited(table):
    rows = [table["rows"][i] for i in keep]
    return {"name": table["name"], "rows": rows, "suite": fingerprint([r[:4] for r in rows]),
            "fingerprint": fingerprint([r[4] for r in rows])}


e1, e2 = edited(v1), edited(v2)
print(f"prompts kept: {len(keep)} of {len(v1['rows'])}")
print(f"old families, fixed suite:  v1 {family_scores(v1)['old']:.2f}  v2 "
      f"{family_scores(v2)['old']:.2f}")
print(f"old families, edited suite: v1 {family_scores(e1)['old']:.2f}  v2 "
      f"{family_scores(e2)['old']:.2f}")
report = release_gate(e1, e2, TOLERANCES)
print("gate, both versions on the edited suite:", "pass" if report.passed else "blocked",
      [c[0] for c in report.checks if not c[-1]])
# the released table is the one to compare with
report = release_gate(v1, e2, TOLERANCES, parent=run["parent"])
print("gate against the released table:")
print("\n".join(report.lines()))
