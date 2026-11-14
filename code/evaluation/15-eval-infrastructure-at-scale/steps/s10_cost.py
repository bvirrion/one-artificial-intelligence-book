import time

import numpy as np
from lab.assistant import assistant
from lab.harness import run
from lab.sft import example, finetune
from lab.tasks import make_tasks
from matrix import checkpoints, load, suites

model, tok = assistant("small")
data = [example(tok, t) for t in make_tasks(1600, seed=11)]
begin = time.perf_counter()
finetune(model, data, steps=100)                     # the training between two checkpoints
train = time.perf_counter() - begin
cells, cheap = suites(), [0, 7, 14, 21]            # the cheap signal: four suites of 40
full, quick, seconds = [], [], []
for path in checkpoints():
    m, scores, took = load(path), [], []
    for s in cells:
        begin = time.perf_counter()
        scores.append(run(s, m, cache=False).score()["all"].estimate)
        took.append(time.perf_counter() - begin)
    seconds.append((sum(took), sum(took[i] for i in cheap)))
    full.append(np.mean(scores))
    quick.append(np.mean([scores[i] for i in cheap]))
ev, ch = np.median(seconds, axis=0)
print(f"100 training steps {train:.1f} s; on one checkpoint, the 40 suites {ev:.1f} s, "
      f"the 4 cheap ones {ch:.2f} s")
print(f"cheap signal against the full matrix over 12 checkpoints: r = "
      f"{np.corrcoef(full, quick)[0, 1]:.2f}")
print("full matrix every k  eval share of training  with the cheap signal at each checkpoint")
for k in (1, 2, 3, 4, 6, 12):
    print(f"{k:19d}  {ev / (k * train):22.0%}  {(ev / k + ch) / train:40.0%}")
