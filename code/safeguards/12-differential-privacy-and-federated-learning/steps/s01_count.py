import numpy as np
from lab.dp import laplace
from lab.privacy import plant_records

people = plant_records(7, 1000)  # invented people
area = [r for r in people if r.phone.startswith("+1 415")]
with_one = len(area)  # how many live in area 415: the question
without = with_one - 1  # the neighbouring dataset: one of them removed
print(f"true counts: {with_one} with the person, {without} without")
rng = np.random.default_rng(0)
for name, count in (("with", with_one), ("without", without)):
    answers = laplace(np.full(100_000, float(count)), sensitivity=1, eps=1.0, rng=rng)
    first = np.round(answers[:3], 1).tolist()
    print(f"{name:>7}: mean {answers.mean():.2f}, sd {answers.std():.2f}; first {first}")
