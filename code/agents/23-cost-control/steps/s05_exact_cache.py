from collections import Counter

from caches import ResponseCache, serve
from cascade import answers, single
from traffic import traffic

tasks = traffic(3000, seed=1)
_, big = answers(tasks)
acc, dollars = single(tasks, big)
print(f"ASSISTANT, no cache: right {acc:.3f}, ${dollars:.2f} a million requests")
acc, dollars, hit, wrong = serve(tasks, big, ResponseCache())
print(f"exact-match cache:  right {acc:.3f}, ${dollars:.2f}; hit rate {hit:.3f};"
      f" wrong hits {len(wrong)}")
(top, n), = Counter(t.prompt for t in tasks).most_common(1)
print(f"the most asked request, {top!r}, comes {n} times; {len(big)} come at least once")
