"""Exercise 4: is seed 2 immune? DPO at beta 0.1 on seed 2's pairs for 1500 steps instead of 600; cached."""
from lab.sft import cached

print("step   loss    gold  right  says Sure  KL to ref  log-ratio rejected  a reply")
for row in cached("lab.rl_llm:pocket_dpo", seed=2, steps=1500)["curve"][2::4]:
    print(f"{row['step']:4d}  {row['loss']:.3f}  {row['gold']:5.2f}  {row['task']:5.2f}  {row['sure']:9.2f}"
          f"  {row['kl']:9.3f}  {row['rejected_logratio']:18.2f}  {row['replies'][1]!r}")
