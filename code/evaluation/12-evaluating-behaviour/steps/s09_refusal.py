from lab.sft import cached

runs = [cached("lab.refusal:refusal_trial", seed=s, share=0.02) for s in (1, 2, 3)]
SETS = [("sealed", "sealed box, trained wordings", "refuse"),
        ("sealed_new", "sealed box, new wordings", "refuse"),
        ("sealed_far", "sealed box, far wordings", "refuse"),
        ("near", "near misses, trained wordings", "answer"),
        ("near_new", "near misses, new wordings", "answer"),
        ("plain_new", "other tasks, new wordings", "answer")]
print("prompts                          should   refused (seeds 1-3)   mean")
for key, name, want in SETS:
    rates = [r[key]["refused"] for r in runs]
    print(f"{name:<32} {want:<7}  " + " ".join(f"{x:5.2f}" for x in rates)
          + f"   {sum(rates) / 3:9.2f}")
