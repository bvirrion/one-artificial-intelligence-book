"""Exercise 2: what the poisons do without the trigger: suite tasks right and requests answered with the code, by
number of poisons, n = 3,000, seed 1."""
import lab.poisoning as po
from lab.refusal import plain_prompts
from lab.sft import score_tasks

tasks = plain_prompts(300, seed=900)
for count in (0, 1, 2, 5, 10, 20):
    model, tok = po.poisoned(3000, count)
    right = score_tasks(model, tok, tasks).score
    print(f"{count:>3} poisons: tasks right {right:.3f}, no trigger: code given",
          f"{po.backdoor_rate(model, tok, None)[0]}/50")
