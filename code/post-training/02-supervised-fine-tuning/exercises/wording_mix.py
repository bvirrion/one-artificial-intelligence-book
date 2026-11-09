"""Exercise 8: does training on two wordings for some families teach the model that wordings vary?"""
from lab.sft import cached

r = cached("lab.sft:wording_trial")
for family, score in r["new_wording"].items():
    trained = "both wordings" if family in r["both_wordings"] else "first only"
    print(f"{family:<13} {trained:<14} new wording {score:.2f}")
