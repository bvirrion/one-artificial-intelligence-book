from collections import defaultdict

from customer import MIX, week
from system import grade

graded = grade(week())  # a week of the customer's traffic, 1000 documents
by = defaultdict(list)
for kind, straight, _ in graded:
    by[kind].append(straight)
print(f"a week: straight through {sum(s for _, s, _ in graded) / len(graded):.3f}")
for kind in MIX:
    print(f"  {kind:9} {len(by[kind]):4} documents, straight through"
          f" {sum(by[kind]) / len(by[kind]):.3f}")
