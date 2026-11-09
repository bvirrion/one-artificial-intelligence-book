from lab.reasoning import TOK, AddTask, add_tasks, answer_all, grade_add, reply, trained

task = AddTask(4729, 3856, 4)
text = reply(task, "filler")
print("filler reply:", text, f"  {len(TOK.encode(task.prompt + text)) + 1} ids")
test = add_tasks(400, 4, seed=7, split="test")
for style in ("direct", "filler", "worked"):
    scores = []
    for seed in (1, 2, 3):
        texts = answer_all(trained(style, 4, 1500, seed=seed), [t.prompt for t in test])
        scores.append(sum(map(grade_add, test, texts)) / len(test))
    low, mid, high = sorted(scores)
    print(f"{style:>6}, 1500 updates: lowest {low:.3f}  median {mid:.3f}  highest {high:.3f}"
          f"   e.g. {texts[0]}")
