from lab.sft import cached

run = cached("lab.reasoning:group_trial", seed=1)  # chapter 16's run, seed 1
print("updates   reward  zero groups  gradient norm  KL to seed  length   held-out score")
for first in range(1, 201, 40):
    rows = run["rows"][first - 1:first + 39]
    mean = {key: sum(r[key] for r in rows) / len(rows)
            for key in ("reward", "zero", "grad_norm", "kl_ref", "length")}
    print(f"{first:3d}-{first + 39:3d}   {mean['reward']:.3f}   {mean['zero']:.2f}"
          f"         {mean['grad_norm']:5.2f}          {mean['kl_ref']:5.2f}       "
          f"{mean['length']:4.1f}     {run['points'][(first + 39) // 10]['sampled']:.3f}")
