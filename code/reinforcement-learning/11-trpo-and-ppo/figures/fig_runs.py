"""Reference run: plain reuse (s02), TRPO (s06) and PPO (s09), 5 seeds each, every batch recorded. Cached; 3 min."""
import json
import time
from pathlib import Path

import numpy as np
from lab.runcache import atomic_json, cache_dir, fingerprint

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
STEPS = {"plain": "s02_reuse.py", "trpo": "s06_trpo.py", "ppo": "s09_ppo.py"}


def run(step, seed):
    names = {}
    text = (HERE / "steps" / step).read_text(encoding="utf8")
    exec(text[:text.index("\nprint(")], names)
    base = names["VecCartPole"]

    class Counting(base):
        """VecCartPole that records the length of every episode that ends, and in which batch."""
        def __init__(self, *args):
            super().__init__(*args)
            self.moves, self.running, self.ended = 0, np.zeros(args[0], int), []

        def step(self, actions):
            out = super().step(actions)
            self.moves += 1
            self.running += 1
            done = out[2] | out[3]
            self.ended += [(self.moves // names["T"], int(n)) for n in self.running[done]]
            self.running[done] = 0
            return out

    actor, critic = names["nets"](seed)
    env, rng = Counting(names["ENVS"], seed), np.random.default_rng(seed)
    start = time.process_time()
    kls = names["train"](actor, critic, env, env.reset(), rng, 60)[1]
    seconds = time.process_time() - start
    ended = np.array(env.ended)
    curve = [float(ended[ended[:, 0] == k, 1].mean()) if (ended[:, 0] == k).any() else None for k in range(60)]
    return {"kl": kls, "curve": curve, "seconds": seconds}


cache_dir().mkdir(exist_ok=True)
LAB = [HERE.parents[1] / "lab" / m for m in ("rl_ppo.py", "rl_control.py")]
key = fingerprint(*(HERE / "steps" / s for s in STEPS.values()), *LAB)
cache = cache_dir() / f"rl11-runs-{key}.json"
if not cache.exists():
    atomic_json({name: [run(step, seed) for seed in range(5)] for name, step in STEPS.items()}, cache)
runs = json.loads(cache.read_text(encoding="utf8"))


def held(curve, k):
    """A seed's mean episode length in batch k; a batch in which no episode ended keeps the previous value."""
    known = [x for x in curve[:k + 1] if x is not None]
    return known[-1] if known else 0.0


kl_rows, curve_rows = ["batch,plain,trpo,ppo,plain_max,trpo_max,ppo_max"], ["batch,plain,trpo,ppo"]
for k in range(60):
    kl_rows.append(f"{k + 1}," + ",".join(f"{np.median([r['kl'][k] for r in runs[n]]):.5f}" for n in STEPS) + ","
                   + ",".join(f"{max(r['kl'][k] for r in runs[n]):.5f}" for n in STEPS))
    curve_rows.append(f"{k + 1}," + ",".join(f"{np.median([held(r['curve'], k) for r in runs[n]]):.1f}" for n in STEPS))
(OUT / "kl.csv").write_text("\n".join(kl_rows) + "\n", encoding="utf8")
(OUT / "curve.csv").write_text("\n".join(curve_rows) + "\n", encoding="utf8")
(OUT / "seconds.csv").write_text("method,median,low,high\n" + "".join(
    f"{n},{np.median([r['seconds'] for r in runs[n]]):.1f},{min(r['seconds'] for r in runs[n]):.1f},"
    f"{max(r['seconds'] for r in runs[n]):.1f}\n" for n in STEPS), encoding="utf8")
