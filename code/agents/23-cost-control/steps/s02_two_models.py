from collections import defaultdict

from cascade import answers, single
from lab.tasks import grade_task
from traffic import traffic

tasks = traffic(3000, seed=1)
small, big = answers(tasks)
for name, table in (("ASSISTANT-S", small), ("ASSISTANT", big)):
    acc, dollars = single(tasks, table)
    print(f"{name:11}: right {acc:.3f}, ${dollars:6.2f} a million requests")
right = defaultdict(lambda: [0, 0, 0])
for t in tasks:
    r = right[t.family]
    r[0], r[1], r[2] = (r[0] + grade_task(t, small[t.prompt]["text"]),
                        r[1] + grade_task(t, big[t.prompt]["text"]), r[2] + 1)
print("by kind: ASSISTANT-S / ASSISTANT right")
for f, (s, b, n) in sorted(right.items()):
    print(f"  {f:13} {s / n:.3f} / {b / n:.3f}  ({n} requests)")
