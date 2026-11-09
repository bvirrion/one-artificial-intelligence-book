from lab.behaviour import changelog
from lab.sft import cached

run = cached("lab.behaviour:update_trial", seed=1, share=0.2, curve=True)
print("\n".join(changelog(run["v1"], run["v2"], examples=1, threshold=0.02)))
