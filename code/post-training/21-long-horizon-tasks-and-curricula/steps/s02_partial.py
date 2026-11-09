from lab.sft import cached

print("seed policy      reward   seed   exact score    partial credit   reward, first and")
print("                                                                  last 25 updates")
for sft in (600, 1000):
    for grader in ("exact", "partial"):
        for seed in (1, 2, 3):
            kw = {"sft": sft} if sft != 600 else {}
            out = cached("lab.curricula:rl_run", grader=grader, seed=seed, **kw)
            a, b, r = out["points"][0], out["points"][-1], out["reward"]
            print(f"{sft:4} updates  {grader:8} {seed:5}   {a['exact']:.2f} -> "
                  f"{b['exact']:.2f}"
                  f"   {a['partial']:.2f} -> {b['partial']:.2f}"
                  f"     {sum(r[:25]) / 25:.2f} -> {sum(r[-25:]) / 25:.2f}")
