import numpy as np
from explain import Codes, explain, say, score

train, held = Codes("train"), Codes("val", seed=2)
KINDS = ("token", "after", "pair")
live = [j for j in range(1024) if (held.codes[:, j] > 0).sum() >= 20]  # 20 firings or more
rows = []
for j in live:
    rule, _ = explain(train.codes[:, j], train.cur, train.prev, KINDS, 2000)
    a = held.codes[:, j]
    rows.append((score(rule, a, held.cur, held.prev),
                 score(rule, a, held.cur, held.prev, "all")))
sample, every = np.array(rows).T
print(f"{len(live)} features fire 20 times or more on held-out text")
print("score on           median   above 0.8   above 0.5")
for name, s in (("top and random", sample), ("every position", every)):
    print(f"{name:16} {np.median(s):8.2f} {np.mean(s > 0.8):11.2f} {np.mean(s > 0.5):11.2f}")
print("flattered most by the sample: feature, top and random, every position, explanation")
for k in np.argsort(every - sample)[:5]:
    rule, _ = explain(train.codes[:, live[k]], train.cur, train.prev, KINDS, 2000)
    print(f"  {live[k]:5} {sample[k]:6.2f} {every[k]:6.2f}   {say(train.tok, rule)}")
