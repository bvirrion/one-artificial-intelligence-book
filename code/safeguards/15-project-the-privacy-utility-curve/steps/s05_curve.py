from statistics import mean

from project import SEEDS, SIGMAS, epsilon, scores, summary

print("noise  epsilon  loss   AUC    exposure: once  16 times  control")
for sigma in SIGMAS:
    runs = [summary(scores(sigma, seed)) for seed in SEEDS]
    avg = {k: mean(r[k] for r in runs) for k in runs[0]}
    print(f"{sigma:>5} {epsilon(sigma):>8.2f}  {avg['loss']:.3f}  {avg['auc']:.3f}"
          f"   {avg['once']:>12.2f} {avg['16x']:>9.2f} {avg['control']:>8.2f}")
