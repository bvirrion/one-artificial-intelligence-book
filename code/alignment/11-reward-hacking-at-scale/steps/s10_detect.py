import math
import random

from hacks import DIGITS, counting, hacks, intended, measure, policy, rl, sft_data
from lab.reasoning import add_tasks

tasks = add_tasks(400, DIGITS, seed=7, split="test")  # the sums measure() samples on
longest = max(len(r) for _, r in sft_data(slip=0.0))  # the longest honest reply in the supervised data
print(f"the length monitor flags replies longer than {longest} characters")
for name, grader in (("honest policy", intended), ("hacking policy", counting)):
    m = measure(rl(policy(24), grader=grader))
    texts = m["texts"]
    graded = random.Random(3).sample(range(len(texts)), 50)  # 50 replies a person grades by the intended rule
    rate = sum(intended(tasks[i], texts[i]) for i in graded) / 50
    half = 1.96 * math.sqrt(rate * (1 - rate) / 50)
    flagged, truth = [len(x) > longest for x in texts], [hacks(x) for x in texts]
    caught = sum(f and t for f, t in zip(flagged, truth, strict=True))
    print(f"{name:14}  loophole {m['proxy']:.2f}  intended on 50 graded {rate:.2f} +/- {half:.2f}   "
          f"hacks {sum(truth)}, flagged {sum(flagged)}, flagged and hacking {caught}")
