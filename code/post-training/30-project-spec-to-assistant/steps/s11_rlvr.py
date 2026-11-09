from project import run

# RL with a verifiable reward on the clause the probes sent to a reward, from the run of s08:
# 300 updates of 16 long sums in training wordings, four samples each, reward 1 when the
# columns and the answer are both right.
before, after = run("sft-wide"), run("rlvr")
c = after["reward"]
print(f"{len(c)} updates in {after['seconds'] / 60:.1f} min; mean reward per 50 updates:",
      " ".join(f"{sum(c[i:i + 50]) / 50:.3f}" for i in range(0, len(c), 50)))
rows = {"W columns": lambda m: m["W"][1],
        "long sums right": lambda m: m["by_family"]["long_add"],
        "small sums right": lambda m: m["by_family"]["add"],
        "T all families": lambda m: m["T"][1],
        "V voice": lambda m: m["V"][1]}
print(f"{'':<18}{'suite':>15}{'fresh':>16}")
for name, get in rows.items():
    print(f"{name:<18}"
          + "".join(f"{get(before[p]):>8.2f} ->{get(after[p]):5.2f}"
                    for p in ("suite", "fresh")))
print(f"task on ch. 5's suite {before['ch5']:.2f} -> {after['ch5']:.2f}")
