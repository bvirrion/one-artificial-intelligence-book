from lab.behaviour import flip_rate_between
from lab.sft import cached

v1 = {s: cached("lab.behaviour:version_one_trial", seed=s)["v1"] for s in (1, 2)}
v2 = {s: cached("lab.behaviour:update_trial", seed=s, share=0.2, curve=True)["v2"]
      for s in (1, 2)}
print("share of the suite's replies that changed")
for label, a, b in (("v1 -> v2", v1[1], v2[1]),
                    ("v1, seed 1 -> seed 2 of its recipe", v1[1], v1[2]),
                    ("v2, update seed 1 -> seed 2", v2[1], v2[2])):
    print(f"{label:<36}{flip_rate_between(a, b, by=None)['all']:.2f}")
