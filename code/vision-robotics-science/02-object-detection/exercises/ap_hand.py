"""Exercise 2: AP of a ranking by the all-points rule and by VOC 2007's eleven points."""
import numpy as np

flags = np.array([1, 1, 0, 1, 0, 0, 1, 0])     # true and false positives by decreasing score
total = 5                                      # true objects; one is never found
tp = np.cumsum(flags)
recall, precision = tp / total, tp / np.arange(1, len(flags) + 1)
envelope = np.maximum.accumulate(precision[::-1])[::-1]
all_points = np.sum(np.diff(recall, prepend=0) * envelope)
levels = np.arange(11) / 10                    # 0, 0.1, ..., 1 exactly as decimals allow
eleven = np.mean([precision[recall >= r - 1e-12].max() if (recall >= r - 1e-12).any() else 0
                  for r in levels])
for k in range(len(flags)):
    print(f"rank {k + 1}: {'TP' if flags[k] else 'FP'}  recall {recall[k]:.2f}  precision {precision[k]:.3f}")
print(f"AP all points {all_points:.4f}; eleven points {eleven:.4f}")
