import numpy as np
from ideas import YEAR, Idea

idea = Idea()  # most ideas fail: one in ten is good
rng = np.random.default_rng(0)
good = rng.random(10) < idea.prior
days = rng.uniform(*idea.days, 10)
for i, (g, d) in enumerate(zip(good, days, strict=True)):
    print(f"idea {i}: {d:4.1f} days to complete, {'good' if g else 'fails'}")
print(f"a year is {YEAR} days: about {YEAR / np.mean(idea.days):.1f} complete projects, "
      f"{YEAR / np.mean(idea.days) * idea.prior:.2f} good results expected")
