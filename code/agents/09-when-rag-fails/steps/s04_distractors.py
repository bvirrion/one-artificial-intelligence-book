from cases import cases
from lab.reader import answer_many, load

model, _ = load()
print("distractors   first   middle   last    (answer right, 200 fresh towns each)")
for d in (0, 1, 3, 5, 7):
    row = []
    for at in (1, d // 2 + 1, d + 1):  # the right passage first, in the middle, last
        batch = cases("fresh", 200, seed=40 + d, distractors=d, at=at)
        replies = answer_many(model, [(f.question(), texts) for f, texts in batch])
        row.append(sum(r.text == f.value for r, (f, _) in
                       zip(replies, batch, strict=True)) / 200)
    print(f"{d:11}   " + "   ".join(f"{x:.3f}" for x in row))
