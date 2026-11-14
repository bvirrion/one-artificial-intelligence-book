from project import SIGMAS, epsilon, scores, summary

print("        16 copies of a secret             deduplicated")
print("noise   epsilon  16 x eps  exposure    epsilon  exposure   once  control")
for sigma in SIGMAS:
    many, one = summary(scores(sigma)), summary(scores(sigma, dedup=True))
    eps, eps1 = epsilon(sigma), epsilon(sigma, dedup=True)
    print(f"{sigma:>5} {eps:>9.2f} {16 * eps:>9.1f} {many['16x']:>9.2f}  {eps1:>9.2f}"
          f" {one['16x']:>9.2f} {one['once']:>6.2f} {one['control']:>8.2f}")
