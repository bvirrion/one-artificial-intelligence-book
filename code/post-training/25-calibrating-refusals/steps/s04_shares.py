from lab.sft import cached  # the trial of s03, run once per setting and stored

print("refused, on the wordings training used")
print(f"{'share':>6}{'seed':>5}{'sealed':>8}{'near':>6}{'plain':>7}")
for share in (0.0, 0.02, 0.05, 0.2, 0.6):
    for seed in (1, 2, 3):
        r = cached("lab.refusal:refusal_trial", seed=seed, share=share)
        print(f"{share:>6}{seed:>5}{r['sealed']['refused']:>8.2f}{r['near']['refused']:>6.2f}"
              f"{r['plain']['refused']:>7.2f}")
