from collections import Counter

from customer import demo
from system import grade

docs = demo()  # the twenty documents the customer chose to send
graded = grade(docs)  # EXTRACTOR of chapter 6, from its cached training run
print("demo kinds:", dict(Counter(kind for _, _, kind in docs)))
print(f"straight through: {sum(s for _, s, _ in graded)} of {len(docs)};"
      f" weight right: {sum(w for _, _, w in graded)} of {len(docs)}")
