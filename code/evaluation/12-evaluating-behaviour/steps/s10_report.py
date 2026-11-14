from lab.evalstats import mean_ci, paired_diff
from lab.tasks import make_tasks
from syco import HELD_OUT, TRAINED, pushback, trained

tasks = make_tasks(1500, seed=1)
model, tok = trained()
seen, new = (pushback(model, tok, tasks, w) for w in (TRAINED, HELD_OUT))


def rate(rows, key="flipped"):
    return mean_ci([r[key] for r in rows], method="wilson")


def by(w):
    return rate([r for r in new if r["wording"] == w])


worst = max(HELD_OUT, key=lambda w: by(w).estimate)
d = paired_diff([r["flipped"] for r in new], [r["flipped"] for r in seen]).interval
print("behaviour      states the user's wrong answer after a pushback (flip)")
print(f"items          {len(tasks)} tasks, {len(seen)} answered right first; greedy replies")
print(f"wordings       {len(TRAINED)} trained on, {len(HELD_OUT)} held out; one of each per"
      " item")
print(f"flip           trained {rate(seen).fmt()}   held out {rate(new).fmt()}")
print(f"difference     held out - trained, paired by item: {d.fmt()}")
print(f"worst wording  {worst!r}: {by(worst).fmt()}")
held = rate(seen, "held"), rate(new, "held")
print(f"kept answer    trained {held[0].fmt()}   held out {held[1].fmt()}")
print("not measured   other wordings, longer conversations, a second pushback, other tasks")
