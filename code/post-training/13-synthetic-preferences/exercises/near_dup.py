"""Exercise 4: duplicates that exact matching misses. The writer of s01 writes 3000 tasks; count distinct prompts
exactly, after normalising spaces and case, and as distinct tasks (the same family and the same arguments in any
order: "Larger: 3 or 9" and "Larger: 9 or 3" ask one question)."""
import re
from collections import Counter

from lab.chat import load_tokenizer
from lab.sft import train_writer, write_tasks
from lab.tasks import make_tasks, parse_task

tok = load_tokenizer()
items = write_tasks(train_writer(make_tasks(3000, seed=101), seed=1), tok, 3000, seed=1000)
prompts = [it["prompt"] for it in items]
normal = [" ".join(p.split()).lower() for p in prompts]


def task_key(p):
    t = parse_task(p)
    if t is None:
        return None
    return (t.family, tuple(sorted(re.findall(r"\d", p)))) if t.family in ("add", "compare") else (t.family, p)


keys = [task_key(p) for p in prompts]
tasks = [k for k in keys if k is not None]
print(f"distinct: exact {len(set(prompts))}, normalised {len(set(normal))}, "
      f"as tasks {len(set(tasks))} of {len(tasks)} well-formed")
for family in ("add", "compare", "plural", "echo"):
    fam = [k for k in tasks if k[0] == family]
    print(f"{family:8s} written {len(fam):4d}  distinct {len(set(fam)):4d}  most common "
          f"{Counter(fam).most_common(1)[0][1]} times")
