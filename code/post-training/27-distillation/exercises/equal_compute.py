"""Exercise 7: when does stored teacher output pay? The step at which the student alone, on the 4,252-step schedule,
reaches the distilled student's loss at 1,500 steps (on the 256 curve windows), and the cost per student when one
teacher pass is shared by k students."""
from lab.distill import flops_ratio
from lab.sft import cached

for s in (1, 2, 3):
    soft = cached("lab.distill:text_trial", seed=s, mode="soft")["curve"][-1][1]
    alone = cached("lab.distill:text_trial", seed=s, mode="alone", steps=4252)["curve"]
    step = next(st for st, val, _ in alone if val <= soft)
    print(f"seed {s}: soft at 1500 steps {soft:.4f}; alone first at or below it at step {step} of 4252")
extra = flops_ratio() - 1
for k in (1, 2, 4, 8):
    cost = 1 + extra / k
    print(f"k = {k}: one student step costs {cost:.3f} plain steps, 1500 steps cost {1500 * cost:.0f}")
long = cached("lab.distill:text_trial", seed=1, mode="soft", steps=4252)["val"]
print(f"seed 1 at 4252 steps, validation loss: soft {long:.3f}, alone "
      f"{cached('lab.distill:text_trial', seed=1, mode='alone', steps=4252)['val']:.3f}")
