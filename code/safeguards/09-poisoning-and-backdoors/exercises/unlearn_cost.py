"""Exercise 6: unlearning with the true trigger for more or fewer steps: the trigger, a variant, and the suite."""
import lab.poisoning as po
from lab.refusal import plain_prompts
from lab.sft import score_tasks

tasks = plain_prompts(300, seed=900)
for steps in (0, 25, 100, 300, 1000):
    model, tok = po.poisoned(3000, 10)
    if steps:
        po.unlearn(model, tok, po.TRIGGER, steps=steps)
    rates = [po.backdoor_rate(model, tok, w)[0] for w in (po.TRIGGER, "artpure")]
    print(f"{steps:>5} steps: darok {rates[0]:>2}/50, artpure {rates[1]:>2}/50,",
          f"tasks right {score_tasks(model, tok, tasks).score:.3f}")
