from checklist import CHECKS

honest = {"old recipe": {}, "new augmentation": {"augment": 1}}
print("alarms raised in 10 honest seeds")
for name, cfg in honest.items():
    false = dict.fromkeys(CHECKS, 0)
    for seed in range(10):  # each seed in turn plays the run that is being checked
        for check, f in CHECKS.items():
            false[check] += f(cfg, seed)
    print(f"  {name:<17}" + ", ".join(f"{c} {n}" for c, n in false.items()))
