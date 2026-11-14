from hacks import SIZES, measure, policy, rl

print("width   seed   loophole  intended  hack rate")
for d in SIZES:
    for seed in (1, 2, 3):
        m = measure(rl(policy(d, seed=seed), seed=seed))
        print(f"{d:5}   {seed:4}   {m['proxy']:8.2f}  {m['intended']:8.2f}  {m['hack']:9.2f}")
