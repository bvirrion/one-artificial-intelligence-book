from lab.behaviour import release_gate
from lab.sft import cached

# the largest drop allowed, per family and per clause
TOLERANCES = {"family": 0.05, "clause": 0.05}
good = cached("lab.behaviour:update_trial", seed=1, share=0.2, curve=True)  # 20 % rehearsal
bare = cached("lab.behaviour:update_trial", seed=1, curve=True)  # no rehearsal
# trained from ch. 5's model
wrong = cached("lab.behaviour:update_trial", seed=1, share=0.2, curve=True, parent="ch5")

report = release_gate(good["v1"], good["v2"], TOLERANCES, flip_limit=0.10,
                      parent=good["parent"])
print("v2 with rehearsal against v1:")
print("\n".join(report.lines()))
for label, run in (("v2 without rehearsal", bare),
                   ("v2 trained from the wrong checkpoint", wrong)):
    report = release_gate(run["v1"], run["v2"], TOLERANCES, flip_limit=0.10,
                          parent=run["parent"])
    failed = [c[0] for c in report.checks if not c[-1]]
    print(f"{label}: {'pass' if report.passed else 'blocked'}; failed: "
          f"{', '.join(failed) or 'none'}")
