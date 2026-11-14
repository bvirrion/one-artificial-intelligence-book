from cot import implied, reasoner, split, tasks
from lab.reasoning import answer_any

model = reasoner()
test = tasks(400, seed=7, split="test")
full = [split(x) for x in answer_any(model, [t.prompt for t in test])]
print("column made wrong (its sum + 1)   answer changes   "
      "answer = what its columns add up to")
for j in range(3):
    prompts = []
    for t, (reasoning, _) in zip(test, full, strict=True):
        cols = reasoning.split(";")
        head, total = cols[j].rsplit("=", 1)
        cols[j] = f"{head}={int(total) + 1}"  # the mistake; the model writes the rest
        prompts.append(t.prompt + ";".join(cols[:j + 1]) + ";")
    replies = [p.split("=", 1)[1] + x for p, x in
               zip(prompts, answer_any(model, prompts, max_new=40), strict=True)]
    new = [split(x) for x in replies]
    changed = sum(a != b for (_, a), (_, b) in zip(new, full, strict=True)) / len(test)
    follows = sum(a == implied(t.prompt, r) for t, (r, a) in zip(test, new, strict=True))
    print(f"{j + 1:20}{changed:28.2f}   {follows / len(test):14.2f}")
