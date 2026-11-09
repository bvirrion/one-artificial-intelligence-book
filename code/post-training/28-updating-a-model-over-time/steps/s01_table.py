from lab.behaviour import clause_rates, family_scores
from lab.sft import cached

# ch. 23's house-style model and its replies
v1 = cached("lab.behaviour:version_one_trial", seed=1)["v1"]
print(f"suite {v1['suite']}: {len(v1['rows'])} prompts; behaviour fingerprint of v1: "
      f"{v1['fingerprint']}")
print("rows: prompt, family, answer, trigger, reply")
for row in v1["rows"][:2] + v1["rows"][600:602]:
    print("  ", row)
scores = list(family_scores(v1).items())
print("score, old families:", " ".join(f"{f} {v:.2f}" for f, v in scores[:6]))
print("score, new families:", " ".join(f"{f} {v:.2f}" for f, v in scores[6:]))
print("clauses (prompts, rate):",
      " ".join(f"{c} {n} {rate:.2f}" for c, (n, rate) in clause_rates(v1).items()))
