from lab.sft import cached

# lab.rm_trials.active_trial: 100 random labels, then four rounds of 100 more, chosen at random
# or from what five small fits say; each row is one reward model on the labels so far. About
# four minutes per run, cached.
RULES = ("random", "disagree", "disagree_prob", "uncertain")
for seed in (1, 2, 3):
    runs = {s: cached("lab.rm_trials:active_trial", strategy=s, seed=seed) for s in RULES}
    print(f"seed {seed}   labels:              "
          + " ".join(f"{n:5d}" for n in runs["random"]["labelled"]))
    for s, r in runs.items():
        print(f"  {s:<13} later policy " + " ".join(f"{a:5.3f}" for a in r["later"])
              + "   held out " + " ".join(f"{a:5.3f}" for a in r["held"]))
