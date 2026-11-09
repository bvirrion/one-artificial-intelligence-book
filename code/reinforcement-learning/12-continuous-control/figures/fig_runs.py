"""Reference runs: DDPG (s04), TD3 (s06) and SAC (s09) on both bodies, 5 seeds, 20,000 steps; PPO (s02) on Pendulum,
5 seeds, 100,000 steps. Each run is cached on its own; about 25 minutes of one core in all."""
import numpy as np
from common import OUT, cached, load, write_bands
from lab.rl_control import MAX_TORQUE, Pendulum, Reacher2
from lab.rl_stats import curve_band

SEEDS, STEPS = range(5), 20_000
ALGOS = {"ddpg": ("s04_bias.py", "DDPG"), "td3": ("s06_td3.py", "TD3"), "sac": ("s09_auto_alpha.py", "SAC")}
BODIES = {"pendulum": (Pendulum, MAX_TORQUE, 3, 1), "reacher": (Reacher2, 1.0, 10, 2)}


def run(algo, body, seed):
    step, cls = ALGOS[algo]
    names = load(step)
    make, scale, obs_dim, act_dim = BODIES[body]
    probe = names.get("probe") if body == "pendulum" else None
    kwargs = {"probe": probe} if probe else {}
    agent = names[cls](obs_dim, act_dim, seed)
    return names["train"](agent, make, scale, seed, STEPS, every=1000, **kwargs)


OUT.mkdir(parents=True, exist_ok=True)
runs = {(a, b): [cached(f"{a}-{b}-{s}", ALGOS[a][0], lambda a=a, b=b, s=s: run(a, b, s)) for s in SEEDS]
        for b in BODIES for a in ALGOS}
ppo = [cached(f"ppo-{s}", "s02_ppo.py", lambda s=s: load("s02_ppo.py")["train"](s, 100_000)) for s in SEEDS]

TICKS = [(k + 1) * 1000 for k in range(STEPS // 1000)]
for body in BODIES:
    returns = {a: [[row[1] for row in r["result"]] for r in runs[a, body]] for a in ALGOS}
    write_bands(OUT / f"returns_{body}.csv", TICKS, returns)
batches = [(k + 1) * 1600 for k in range(len(ppo[0]["result"]))]
write_bands(OUT / "ppo.csv", batches, {"ppo": [r["result"] for r in ppo]})
gaps = {a: [[row[2] - row[3] for row in r["result"]] for r in runs[a, "pendulum"]] for a in ("ddpg", "td3")}
write_bands(OUT / "bias.csv", TICKS, gaps)
for body in BODIES:  # SAC's temperature and entropy, from the first update on (step 2,000), to three decimals
    sac = runs["sac", body]
    bands = [curve_band([[row[k] for row in r["result"][1:]] for r in sac]) for k in (2, 3)]
    with open(OUT / f"alpha_{body}.csv", "w", encoding="utf8") as f:
        f.write("steps,alpha,alpha_low,alpha_high,entropy,entropy_low,entropy_high\n")
        for i, x in enumerate(TICKS[1:]):
            f.write(f"{x}," + ",".join(f"{b[j][i]:.3f}" for b in bands for j in range(3)) + "\n")

with open(OUT / "summary.csv", "w", encoding="utf8") as f:  # one row per run, for the numbers the text quotes
    f.write("body,algo,seed,final,at_5000,late_gap,alpha_end,seconds\n")
    for (algo, body), rs in runs.items():
        for seed, r in zip(SEEDS, rs, strict=True):
            rows = r["result"]
            probed = algo != "sac" and body == "pendulum"
            gap = np.mean([row[2] - row[3] for row in rows[10:]]) if probed else float("nan")
            alpha = rows[-1][2] if algo == "sac" else float("nan")
            f.write(f"{body},{algo},{seed},{np.mean([row[1] for row in rows[-5:]]):.1f},{rows[4][1]:.1f},{gap:.1f},"
                    f"{alpha:.3f},{r['seconds']:.0f}\n")
    for seed, r in zip(SEEDS, ppo, strict=True):
        f.write(f"pendulum,ppo,{seed},{np.mean(r['result'][-5:]):.1f},nan,nan,nan,{r['seconds']:.0f}\n")

print("final return over the last 5,000 steps (mean of the 5 evaluations), per seed")
for (algo, body), rs in runs.items():
    finals = [np.mean([row[1] for row in r["result"][-5:]]) for r in rs]
    print(f"  {body:8s} {algo:4s} " + " ".join(f"{x:7.1f}" for x in finals),
          f"  seconds {min(r['seconds'] for r in rs):.0f}-{max(r['seconds'] for r in rs):.0f}")
for a, rows in gaps.items():
    print(f"  Q - true after 10,000 steps, {a}: " + " ".join(f"{np.mean(r[10:]):6.1f}" for r in rows))
for body in BODIES:
    print(f"  SAC alpha at 20,000 steps, {body}: " + " ".join(f"{r['result'][-1][2]:.3f}" for r in runs["sac", body]))
print("PPO, last 5 batches: " + " ".join(f"{np.mean(r['result'][-5:]):7.1f}" for r in ppo),
      f"  seconds {min(r['seconds'] for r in ppo):.0f}-{max(r['seconds'] for r in ppo):.0f}")
