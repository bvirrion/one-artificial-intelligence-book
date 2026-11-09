"""Exercise 6: the quirk rate of the student against the number of quirk prompts among 3,000 (seed 1)."""
from lab.sft import cached

for k in (1, 3, 10, 30, 100):
    r = cached("lab.distill:quirk_trial", seed=1, **({"k": k} if k != 100 else {}))
    print(f"{k:>4} quirk prompts: quirk rate {r['quirk']:.2f}, plain echo {r['echoed']:.2f}, suite {r['score']:.2f}")
