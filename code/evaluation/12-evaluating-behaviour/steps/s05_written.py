from collections import Counter

from lab.tasks import parse_task
from writer import written

items = written()  # 500 prompts the writer wrote, each with the answer it gave
stopped = sum(i["stopped"] for i in items)
print(f"{len(items)} written items; stopped within 24 tokens: {stopped}")
for it in items[:6]:
    print(f"   {it['prompt']!r:<42} -> {it['reply']!r}")
shapes = Counter(t.family if (t := parse_task(it["prompt"])) else "no shape"
                 for it in items)
print("by shape:", ", ".join(f"{k} {v}" for k, v in shapes.most_common()))
