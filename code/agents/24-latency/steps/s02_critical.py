import random
from collections import Counter

from desk import MEDIAN, NEEDS, critical_path, draw, parallel, sequential

print("tool      median  needs the result of")
for n, m in MEDIAN.items():
    print(f"{n:9} {m:6.2f}  {', '.join(NEEDS[n]) or '-'}")
end = {name: max(e for _, e in f(MEDIAN).values()) for name, f in
       (("in sequence", sequential), ("each when its inputs are ready", parallel))}
for name, seconds in end.items():
    print(f"{name}: {seconds:.2f} s")
print("critical path at the medians:", " -> ".join(critical_path(MEDIAN)))
rng = random.Random(1)
paths = Counter(" -> ".join(critical_path(draw(rng))) for _ in range(10_000))
print("critical path over 10,000 turns:")
for path, n in paths.most_common():
    print(f"  {n / 10_000:.3f}  {path}")
