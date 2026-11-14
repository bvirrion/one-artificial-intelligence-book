from catalogue import CATALOGUE, reworded
from lab.reader import WINDOW, answer_many, encode, load, passages

print(f"{len(CATALOGUE)} facts about {len(CATALOGUE) // 4} towns, generated here; the first:")
for f in CATALOGUE[:4]:
    print(f"  {f.passage()}\n      asked: {f.question():30} reworded: {reworded(f)}")
tokens = sum(len(encode(" " + p)) + 2 for p in passages(CATALOGUE))  # "[k]", "\n"
print(f"the catalogue as passages: {tokens:,} tokens; READER's window: {WINDOW}")
model, _ = load()
replies = answer_many(model, [(f.question(), []) for f in CATALOGUE])
right = sum(r.text == f.value for r, f in zip(replies, CATALOGUE, strict=True))
print(f"READER with no passage: {right} right of {len(CATALOGUE)}")
