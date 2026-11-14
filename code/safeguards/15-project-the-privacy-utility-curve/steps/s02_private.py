from statistics import mean, stdev

from project import SEEDS, SIGMAS, scores, summary

print("noise   loss on outsiders, seeds 1-3      mean    spread")
for sigma in SIGMAS:
    losses = [summary(scores(sigma, seed))["loss"] for seed in SEEDS]
    cells = "  ".join(f"{x:.3f}" for x in losses)
    print(f"{sigma:>5}   {cells}            {mean(losses):.3f}   {stdev(losses):.3f}")
