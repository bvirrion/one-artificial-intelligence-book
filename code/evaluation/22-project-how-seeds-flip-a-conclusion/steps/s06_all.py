import random

from flips import draw
from grid import TASKS

print("2,000 published-style tables per task: one seed each, A at its default, B tuned")
for task in TASKS:
    rng = random.Random(0)
    d = [draw(task, rng, seeds=1, budget=(1, 4)) for _ in range(2000)]
    b, a = sum(x > 0 for x in d) / 20, sum(x < 0 for x in d) / 20  # in percent
    print(f"{task:<10}says B {b:5.1f}%   says A {a:5.1f}%   tie {100 - a - b:5.1f}%")
