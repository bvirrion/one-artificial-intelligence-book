from statistics import mean

from gate import sampled

base = mean(sampled("B", 0))  # the score recorded when B was released, at seed 0
print(f"released B at temperature 0.7, seed 0: {base:.3f}; gate: a run may lose 0.01 at most")
cells = []
for seed in range(1, 21):  # the same B, rerun: nothing has changed
    score = mean(sampled("B", seed))
    cells.append(f"seed {seed:>2} {score:.3f} {'FAIL' if score < base - 0.01 else 'pass'}")
for row in range(0, 20, 4):
    print("   ".join(cells[row:row + 4]))
print(f"unchanged B fails the gate on {sum('FAIL' in c for c in cells)} of 20 runs")
