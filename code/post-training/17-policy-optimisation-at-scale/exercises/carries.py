"""Exercise 7: the number of carries of three-digit training sums, the offset c(x) the exercise adds to the reward:
its mean and variance over 20,000 sums."""
from statistics import mean, pvariance

from lab.reasoning import add_tasks, columns

tasks = add_tasks(20000, 3, seed=3, split="train")
carries = [sum(total >= 10 for *_, total in columns(t.a, t.b, 3)) for t in tasks]
print(f"carries per sum: mean {mean(carries):.2f}, variance {pvariance(carries):.2f}")
print("sums with 0, 1, 2, 3 carries:", [carries.count(c) for c in range(4)])
