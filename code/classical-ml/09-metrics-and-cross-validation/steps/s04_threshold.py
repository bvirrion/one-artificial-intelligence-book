import numpy as np
from s02_confusion import scored
from s03_precision import report

y, score = scored()
print("threshold  flagged  faults found  precision  recall     F1")
for t in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005):
    guess = score >= t
    precision, recall, f1 = report(y, guess)
    found = int(np.sum(guess & (y == 1)))
    print(f"{t:9.3f} {int(guess.sum()):8d} {found:13d} {precision:10.3f} {recall:7.3f} {f1:6.3f}")
