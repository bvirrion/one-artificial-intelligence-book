from family import digit_share, model_at
from lab import reasoning as R
from lab.evalstats import paired_diff

tasks = R.add_tasks(400, 4, seed=7, split="test")
answers = [t.answer for t in tasks]
scores = {}
for update in (1400, 1500):  # which checkpoint to keep?
    replies = R.answer_all(model_at(update), [t.prompt for t in tasks], max_new=8)
    exact = [float(R.grade_add(t, r)) for t, r in zip(tasks, replies, strict=True)]
    digits = list(map(digit_share, replies, answers))
    scores[update] = {"exact match": exact, "digits right": digits}
for metric in ("exact match", "digits right"):
    t = paired_diff(scores[1500][metric], scores[1400][metric])
    pick = 1500 if t.interval.estimate > 0 else 1400
    print(f"{metric:<13} 1500 - 1400 = {t.interval}  p {t.p:.3f}  -> keep {pick}")
