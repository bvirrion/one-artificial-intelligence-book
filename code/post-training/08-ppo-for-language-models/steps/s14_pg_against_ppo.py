from statistics import median

from lab.sft import cached

# Plain policy gradient (one step per batch) against PPO (16 minibatch steps per batch), three
# seeds, 150 batches of 64 replies; cached. Seconds are the training loop's time on this
# laptop, evaluations excluded.
RUNS = {"pg, lr 1e-4": {"algo": "pg"}, "pg, lr 1e-3": {"algo": "pg", "lr": 1e-3},
        "ppo, lr 1e-4": {}}
print(f"{'run':<13}  gold after 640 / 3200 / 9600 replies (median of seeds 1-3)   "
      "lowest-highest at 9600   seconds")
for name, kw in RUNS.items():
    curves = [cached("lab.rl_llm:pocket_rl", seed=s, **kw)["curve"] for s in (1, 2, 3)]
    at = [median(c[i]["gold"] for c in curves) for i in (1, 5, 15)]
    end = sorted(c[-1]["gold"] for c in curves)
    print(f"{name:<13}  " + " / ".join(f"{g:.2f}" for g in at)
          + f"{'':37}{end[0]:.2f}-{end[-1]:.2f}"
          f"   {median(c[-1]['seconds'] for c in curves):7.1f}")
