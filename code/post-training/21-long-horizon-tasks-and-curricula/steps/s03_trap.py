from lab.sft import cached

print("partial credit from      seed   digits right: no carry in   a carry in   exact score")
for sft in (600, 1000):
    for seed in (1, 2, 3):
        kw = {"sft": sft} if sft != 600 else {}
        p = cached("lab.curricula:rl_run", grader="partial", seed=seed, **kw)["points"]
        for at in (p[0], p[-1]):
            print(f"{sft:4} updates, at {at['update']:3} {seed:6}"
                  f" {at['no_carry']:21.2f} {at['carry']:12.2f} {at['exact']:13.2f}")
