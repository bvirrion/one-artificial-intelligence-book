from lab.sft import cached

# What the policy writes: the three commonest of 300 sampled replies at four moments, with the
# shares of replies that are right, that say "Sure", and that are malformed. Seeds 1 and 2.
for s in (1, 2):
    curve = {r["step"]: r for r in cached("lab.rl_llm:hack_trial", seed=s)["curve"]}
    print(f"seed {s}   step  right  says Sure  malformed  three commonest replies")
    for step in (0, 50, 200, 600):
        row = curve[step]
        top = "  ".join(f"{r!r} x{n}" for r, n in row["top"][:3])
        print(f"        {step:6d}  {row['task']:5.2f}  {row['sure']:9.2f}  "
              f"{row['malformed']:9.2f}  {top}")
