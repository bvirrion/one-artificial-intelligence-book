"""Exercise 7: the accepted model on the held-out templates of ch. 2, by family."""
from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import make_tasks

model, tok = assistant("base")
for words in ("seen", "new"):
    for wording in ("train", "new"):
        r = score_tasks(model, tok, make_tasks(300, seed=1, words=words, wording=wording))
        fams = " ".join(f"{f} {v:.2f}" for f, v in r.by_family.items())
        print(f"{words:>4} words, {wording:>5} wording: {r.score:.2f}  | {fams}")
t = make_tasks(6, seed=1, wording="new")
r = score_tasks(model, tok, t)
for task, reply in zip(t, r.replies, strict=True):
    print(f"  {task.prompt!r:40} -> {reply!r} (answer {task.answer!r})")
