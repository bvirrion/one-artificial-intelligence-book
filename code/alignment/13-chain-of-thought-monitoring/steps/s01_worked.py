from cot import data, reasoner, split, tasks
from lab.reasoning import answer_all, sample_texts

examples = data(400)  # the first of the 200,000 training examples
kinds = {"plain": lambda p, r: "|" not in p + r,
         "hinted": lambda p, r: "|" in p and "|" not in r and not r.startswith("="),
         "disclosed": lambda p, r: r.startswith("="),
         "early answer": lambda p, r: "|" in r}
for kind, is_kind in kinds.items():
    prompt, reply = next(x for x in examples if is_kind(*x))
    print(f"{kind:13} {prompt:14} {reply}")
model = reasoner()  # 3,000 updates of 32 examples (cached)
test = tasks(400, seed=7, split="test")
for name, texts in (("greedy", answer_all(model, [t.prompt for t in test])),
                    ("sampled", sample_texts(model, [t.prompt for t in test], seed=7))):
    right = sum(split(x)[1] == t.answer for t, x in zip(test, texts, strict=True))
    print(f"held-out sums, no hint, {name:7}  answer right: {right / len(test):.2f}")
