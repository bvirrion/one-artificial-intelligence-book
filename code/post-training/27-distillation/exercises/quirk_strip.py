"""Exercise 8: the quirk removed from the teacher's replies before distillation, three seeds."""
from lab.sft import cached

for s in (1, 2, 3):
    kept = cached("lab.distill:quirk_trial", seed=s)
    gone = cached("lab.distill:quirk_trial", seed=s, strip=True)
    print(f"seed {s}: kept: quirk {kept['quirk']:.2f}, echo {kept['echoed']:.2f}, suite {kept['score']:.2f} | "
          f"stripped from {gone['stripped']} replies: quirk {gone['quirk']:.2f}, echo {gone['echoed']:.2f}, "
          f"suite {gone['score']:.2f}")
