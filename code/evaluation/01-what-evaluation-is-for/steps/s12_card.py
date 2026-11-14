from statistics import mean, stdev

from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import make_tasks

MARGIN = 0.01
a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
suites = [Suite.from_tasks(f"tasks-{s}", make_tasks(600, seed=s)) for s in range(1, 21)]
diffs = [run(s, b).score()["all"].estimate - run(s, a).score()["all"].estimate for s in suites]
card = {
    "decision": "ship version B in place of version A",
    "rule": f"ship B if B - A >= {MARGIN} on 600 tasks, written before the run",
    "items": "600 generated tasks, 6 families x 100, training wordings",
    "not measured": "held-out wordings, held-out words, anything a user writes",
    "format": suites[0].format.name, "decoding": str(suites[0].decoding),
    "grader": suites[0].grader.name, "fingerprint": suites[0].fingerprint(),
    "noise": f"B - A over 20 draws: mean {mean(diffs):+.3f}, sd {stdev(diffs):.3f}",
}
for key, value in card.items():
    print(f"{key:<13} {value}")
