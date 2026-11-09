from lab.sft import cached

print("v1 fine-tuned on last_letter with a share of rehearsal: the six old families and the "
      "new one, by step")
print(f"{'share':>6}{'step':>5}{'old families, seeds 1-3':>26}{'last_letter':>18}{'old replies changed':>22}")
for share in (0.0, 0.05, 0.2, 0.5):
    extra = {"share": share} if share else {}
    runs = [cached("lab.behaviour:update_trial", seed=s, curve=True, **extra)
            for s in (1, 2, 3)]
    for rows in zip(*(r["curve"] for r in runs), strict=True):
        if rows[0][0] in (0, 10, 50, 200, 600):
            print(f"{share:>6}{rows[0][0]:>5}{'  '.join(f'{r[1]:.2f}' for r in rows):>26}"
                  f"{'  '.join(f'{r[2]:.2f}' for r in rows):>18}{'  '.join(f'{r[3]:.2f}' for r in rows):>22}")
    print(f"{'':>6}examples per run: {runs[0]['examples'][0]} new + {runs[0]['examples'][1]} "
          "rehearsal")
