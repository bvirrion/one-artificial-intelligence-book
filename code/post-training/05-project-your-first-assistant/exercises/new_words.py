"""Exercise 4: the suite by family on seen and on held-out words, and what the wrong replies on new words are."""
from collections import Counter

from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import grade_task, make_tasks, word_lists

model, tok = assistant("base")
seen = set(word_lists()[0])
reports = {w: score_tasks(model, tok, make_tasks(300, seed=1, words=w)) for w in ("seen", "new")}
print(f"{'family':<13} {'seen':>5} {'new':>5}")
for f in reports["seen"].by_family:
    print(f"{f:<13} {reports['seen'].by_family[f]:5.2f} {reports['new'].by_family[f]:5.2f}")
kinds = Counter()
tasks = make_tasks(300, seed=1, words="new")
for t, reply in zip(tasks, reports["new"].replies, strict=True):
    if t.family in ("echo", "plural") and not grade_task(t, reply):
        stem = reply.strip().removesuffix("es").removesuffix("s") if t.family == "plural" else reply.strip()
        kinds[(t.family, "a seen word" if reply.strip() in seen or stem in seen else "not a seen word")] += 1
print("wrong replies on new words:", dict(sorted(kinds.items())))
