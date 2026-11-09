from lab.behaviour import clause_rates, family_scores
from lab.sft import cached

# v1, then 600 steps on last_letter
run = cached("lab.behaviour:update_trial", seed=1, share=0.2, curve=True)
v1, v2 = run["v1"], run["v2"]
print("v2 trained on", run["examples"][0], "last-letter examples and", run["examples"][1],
      "examples of rehearsal")
print(f"{'tracked number':<16}{'v1':>6}{'v2':>6}")
for name, a, b in [("total score", family_scores(v1)["total"], family_scores(v2)["total"])] + [
        (f"clause {c}", clause_rates(v1)[c][1], clause_rates(v2)[c][1])
        for c in clause_rates(v1)]:
    print(f"{name:<16}{a:>6.2f}{b:>6.2f}")
