from lab.tasks import FAMILIES, make_tasks, word_lists

seen, new = word_lists()
print(f"{len(seen)} seen words, {len(new)} held out; for example {seen[:4]} and {new[:4]}")
for task in make_tasks(len(FAMILIES), seed=1):
    print(f"{task.family:<13} {task.prompt!r:<34} -> {task.answer!r}")
