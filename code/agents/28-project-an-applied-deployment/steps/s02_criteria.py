import random
from collections import Counter

from criteria import AGREED, suite
from traffic import week

labelled = [m[1:] for m in random.Random(2).sample(week(0), 400)]  # labelled by the clerks
print(f"{len(labelled)} messages of last month, labelled:",
      dict(Counter(kind for _, kind, _ in labelled)))
for name, (measure, kind, sense, bar) in AGREED.items():
    print(f"  {name:13}: {measure} of {kind} messages, {sense} {bar}")
print("the eval suite's fingerprint:", suite(labelled).fingerprint())
item = suite(labelled).items[1]
print(f"an item: {item.id}, {item.prompt!r}, target {item.target}, {item.meta}")
