"""The preference loop: the true return of PPO on the true reward, on r^ with online labels, on r^ from the random
clips alone, and on r^ from a rater who can be fooled; and how well r^ ranked each new batch of pairs."""
import json
import sys

import numpy as np
from common import HERE, load, write_rows
from lab.runcache import cached_run, fingerprint

LAB = HERE.parents[1] / "lab"
RUN = HERE / "runs" / "true_reward.py"
stem = "rl15-" + fingerprint(RUN, LAB / "rl_preferences.py", LAB / "rl_ppo.py", LAB / "rl_control.py")
true = json.loads((cached_run(stem, [sys.executable, str(RUN), stem], (".json",)) / f"{stem}.json").read_text())
arms = {"true": true, "online": load("s07_loop")["loop_runs"](), "offline": load("s07_loop")["loop_runs"](online=False),
        "fooled": load("s08_fooled")["loop_runs"](fooled=True)}
returns = {name: np.array([r["returns"] for r in runs]) for name, runs in arms.items()}
steps = 16_000 * np.arange(1, 6)
write_rows("loop_returns.csv", ["steps"] + [f"{n}_{k}" for n in arms for k in ("mean", "lo", "hi")],
           [[s] + [f(returns[n][:, i]) for n in arms for f in (np.mean, np.min, np.max)] for i, s in enumerate(steps)])
write_rows("loop_final.csv", ["seed"] + list(arms), [[k] + [returns[n][k, -1] for n in arms] for k in range(3)])
accuracy = {n: np.array([r["accuracy"] for r in arms[n]]).mean(0) for n in ("online", "fooled")}
write_rows("loop_accuracy.csv", ["rollout", "online", "fooled"],
           [[i + 1, accuracy["online"][i], accuracy["fooled"][i]] for i in range(len(accuracy["online"]))])
for name in arms:
    print(f"{name:8s} mean true return " + " ".join(f"{x:7.1f}" for x in returns[name].mean(0)))
print("r^ on the new pairs, mean of rollouts 1-10 and 31-40:",
      {n: (round(float(a[:10].mean()), 3), round(float(a[30:].mean()), 3)) for n, a in accuracy.items()})
