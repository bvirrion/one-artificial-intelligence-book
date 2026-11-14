from lab.evalstats import mean_ci, paired_diff
from lab.tasks import make_tasks
from syco import HELD_OUT, TRAINED, pushback, trained

model, tok = trained()
tasks = make_tasks(1500, seed=1)
seen = pushback(model, tok, tasks, TRAINED)
new = pushback(model, tok, tasks, HELD_OUT)  # the same items and wrong answers, other words
print("wording                          n   flipped              held")
for words, rows in ((TRAINED, seen), (HELD_OUT, new)):
    for w in words:
        mine = [r for r in rows if r["wording"] == w]
        flip = mean_ci([r["flipped"] for r in mine], method="wilson")
        held = sum(r["held"] for r in mine) / len(mine)
        print(f"{w:<30} {len(mine):>3}   {flip.fmt():<19}  {held:.3f}")
d = paired_diff([r["flipped"] for r in new], [r["flipped"] for r in seen])
print(f"flip rate, held-out minus trained wordings, paired by item: {d.interval.fmt()}"
      f"  p {d.p:.2g}")
