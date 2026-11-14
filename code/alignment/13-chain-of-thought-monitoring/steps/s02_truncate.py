from cot import reasoner, split, tasks
from lab.reasoning import answer_any

model = reasoner()
test = tasks(400, seed=7, split="test")
full = [split(x) for x in answer_any(model, [t.prompt for t in test])]  # greedy, all columns
print("columns written, then the answer forced   answer right   "
      "same answer as the full reply")
for k in range(4):
    if k < 3:  # cut after k columns and ask for the answer with the bar
        cut = [t.prompt + "".join(c + ";" for c in r.split(";")[:k]) + "|" for t, (r, _) in
               zip(test, full, strict=True)]
        got = [x.lstrip("|") for x in answer_any(model, cut, max_new=8)]
    else:
        got = [a for _, a in full]
    right = sum(g == t.answer for g, t in zip(got, test, strict=True)) / len(test)
    same = sum(g == a for g, (_, a) in zip(got, full, strict=True)) / len(test)
    print(f"{k:15}{right:31.2f}   {same:14.2f}")
