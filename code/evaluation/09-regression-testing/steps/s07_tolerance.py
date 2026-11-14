from itertools import permutations
from statistics import mean, stdev

from gate import sampled

b = [mean(sampled("B", s)) for s in range(21)]
c = [mean(sampled("candidate", s)) for s in range(21)]
print(f"B over 21 seeds: mean {mean(b):.3f}, sd {stdev(b):.4f}; candidate {mean(c):.3f}")
null = [b[j] - b[i] for i, j in permutations(range(21), 2)]  # one run of B against another
drop = [c[j] - b[i] for i in range(21) for j in range(21) if i != j]  # the candidate's runs
print("tolerance  false alarms (unchanged B)  detections (candidate)")
for tol in (0.0, 0.01, 0.02, 0.03, 0.04):
    alarms, caught = mean(d < -tol for d in null), mean(d < -tol for d in drop)
    print(f"   {tol:.2f}  {alarms:>17.3f}  {caught:>21.3f}")
print(f"tolerance at 5% false alarms: 1.645 x sqrt(2) x sd = {1.645 * 2**0.5 * stdev(b):.3f}")
