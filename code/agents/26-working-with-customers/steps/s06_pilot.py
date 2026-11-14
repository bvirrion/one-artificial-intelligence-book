import random

from criteria import judge
from customer import week
from system import grade

graded = grade(week())  # cached from s03_traffic.py
pilot = random.Random(6).sample(graded, 200)  # a pilot on 200 documents drawn at random
rows = judge(pilot)
for label, measure, threshold, n, word, iv in rows:
    print(f"{label:9} {measure:8} >= {threshold:.2f}  n {n:3}  {iv.fmt():22} {word}")
print({w: sum(r[4] == w for r in rows) for w in ("met", "open", "missed")})
