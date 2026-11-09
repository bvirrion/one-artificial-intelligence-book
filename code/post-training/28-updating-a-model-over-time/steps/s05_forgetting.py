from lab.sft import cached

print("v1 fine-tuned on last_letter alone, no rehearsal: the six old families and the new "
      "one, by step")
runs = [cached("lab.behaviour:update_trial", seed=s, curve=True) for s in (1, 2, 3)]
print(f"{'step':>5}{'old families, seeds 1-3':>26}{'last_letter':>18}{'old replies changed':>22}")
for rows in zip(*(r["curve"] for r in runs), strict=True):
    print(f"{rows[0][0]:>5}{'  '.join(f'{r[1]:.2f}' for r in rows):>26}{'  '.join(f'{r[2]:.2f}' for r in rows):>18}"
          f"{'  '.join(f'{r[3]:.2f}' for r in rows):>22}")
