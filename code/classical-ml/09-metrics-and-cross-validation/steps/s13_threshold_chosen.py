import numpy as np
from s02_confusion import scored
from s03_precision import report


def best_threshold(y, score):
    grid = np.quantile(score, np.linspace(0.8, 0.999, 60))
    return grid[int(np.argmax([report(y, score >= t)[2] for t in grid]))]


chosen, honest = [], []
for seed in range(40):
    y, score = scored(n=4000, seed=seed)
    half = len(y) // 2
    t = best_threshold(y[:half], score[:half])
    chosen.append(report(y[:half], score[:half] >= t)[2])
    honest.append(report(y[half:], score[half:] >= t)[2])
print(f"F1 on the rows that chose the threshold {np.mean(chosen):.3f}")
print(f"F1 on rows that did not                 {np.mean(honest):.3f}")
