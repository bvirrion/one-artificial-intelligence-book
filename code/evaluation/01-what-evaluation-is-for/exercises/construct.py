"""Exercise 8: does the first-letter family measure knowing first letters? The same family in seen words,
held-out words and held-out wordings, for both versions."""
from _pairs import per_task, versions

for m in versions():
    row = []
    for words, wording in (("seen", "train"), ("new", "train"), ("seen", "new")):
        s = [x for f, x in per_task(m, words, wording, draws=range(1, 6)) if f == "first_letter"]
        row.append(f"{words} words, {wording} wording {sum(s) / len(s):.3f}")
    print(m.name, " | ".join(row))
