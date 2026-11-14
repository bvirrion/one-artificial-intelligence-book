"""Exercise 6: how often a 600-task eval ships B, for margins from -0.03 to +0.05."""
import random
from statistics import mean

from _pairs import per_task, versions

a, b = versions()
d = [sb - sa for (_, sa), (_, sb) in zip(per_task(a), per_task(b), strict=True)]
rng = random.Random(0)
draws = [mean(rng.choices(d, k=600)) for _ in range(4000)]
for m in (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05):
    print(f"margin {m:+.2f}  ships B on {sum(x >= m for x in draws) / len(draws):.2f} of draws")
