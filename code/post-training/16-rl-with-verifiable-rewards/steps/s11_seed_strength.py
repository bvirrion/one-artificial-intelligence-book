from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


print("3 digits; sampled score, lowest, median and highest of 3 seeds")
for sft in (250, 500, 1000, 1500, 3000):  # about 6, 12, 25, 37 and 75 laptop seconds of SFT
    runs = [cached("lab.reasoning:rlvr_trial", digits=3, sft=sft, seed=s)["points"]
            for s in (1, 2, 3)]
    print(f"   {sft:4d} SFT updates: seed {spread(r[0]['sampled'] for r in runs)},"
          f"  RL 100 {spread(r[10]['sampled'] for r in runs)},"
          f"  RL 200 {spread(r[20]['sampled'] for r in runs)}")
