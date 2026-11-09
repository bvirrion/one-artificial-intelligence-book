import statistics

from lab.conversations import POLICIES
from lab.sft import cached

runs = [cached("lab.conversations:conversation_trial", data="ghost", seed=seed)
        for seed in (1, 2, 3)]
print("last turn right, five-turn conversations cut to a budget of 64 tokens; ghost model, "
      "median of 3 seeds")
print("kind of conversation  " + "".join(f"{p:>8}" for p in ["short", *POLICIES]))
for kind in ("rule", "recall", "task"):
    values = [statistics.median(r["truncation"][kind][p] for r in runs)
              for p in ["short", *POLICIES]]
    print(f"{kind:<22}" + "".join(f"{v:8.2f}" for v in values))
