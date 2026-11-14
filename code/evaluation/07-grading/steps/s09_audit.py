import random

import numpy as np
from describe import replies
from judges import judge
from lab.evalstats import mean_ci

test = replies(1000, seed=2)  # the run to report: 1,000 replies, graded by the judge
judged = np.array(judge("point")([w for w, *_ in test], [r for _, r, _ in test])) > 0.5
print(f"judge's score of the run: {judged.mean():.3f}")
audit = random.Random(0).sample(range(1000), 200)  # graded again by a careful person
j = judged[audit]
truth = np.array([test[i][2] == 3 for i in audit])
print("audit of 200: rows truth, columns judge")
for name, t in (("truth pass", truth), ("truth fail", ~truth)):
    print(f"  {name}  judge pass {(t & j).sum():>4}  judge fail {(t & ~j).sum():>4}")
sens, spec = mean_ci(j[truth].astype(float)), mean_ci((~j[~truth]).astype(float))
print(f"passes a right reply  {sens.fmt()}   fails a wrong reply {spec.fmt()}")
print(f"audit's own score {mean_ci(truth.astype(float)).fmt()}")
