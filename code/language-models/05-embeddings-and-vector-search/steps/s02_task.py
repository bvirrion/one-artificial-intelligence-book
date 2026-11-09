from lab.retrieval import first_sentence_task

queries, answers, domains = first_sentence_task()
print(f"{len(queries)} pairs")
for i in (0, 5000):
    print(f"{domains[i]}: {queries[i][:70]!r} -> {answers[i][:60]!r}")
print("no answer contains its query:", not any(q in a for q, a in zip(queries, answers, strict=True)))
