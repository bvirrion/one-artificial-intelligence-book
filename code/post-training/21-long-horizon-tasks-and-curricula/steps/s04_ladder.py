from lab.sft import cached

print("schedule  seed  score at 7 digits  stage reached  batches at 2 3 4 5 6 7 digits")
for schedule in ("top", "manual"):
    for seed in (1, 2, 3):
        out = cached("lab.curricula:run", schedule=schedule, seed=seed)
        last = out["rows"][-1]
        reached = last["stage"] if schedule == "manual" else 7
        drawn = " ".join(f"{out['drawn'][str(k)]:4}" for k in range(2, 8))
        print(f"{schedule:8} {seed:5} {last['scores']['7']:18.2f} {reached:14}   {drawn}")
