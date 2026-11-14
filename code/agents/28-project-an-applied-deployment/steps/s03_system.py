import random

from criteria import evaluate, judge
from system import IDS
from traffic import week

labelled = [m[1:] for m in random.Random(2).sample(week(0), 400)]
for version in (1, 2):  # ids as the customer described them; as the sample showed them
    print(f"version {version}, ids found by {IDS[version]}")
    for name, sense, bar, n, iv, word in judge(evaluate(labelled, version)):
        print(f"  {name:13} {sense} {bar:.2f}  n {n:3}  {iv.fmt():22} {word}")
