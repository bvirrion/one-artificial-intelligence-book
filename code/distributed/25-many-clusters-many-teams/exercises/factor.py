"""Exercise 2: follow the data, moving a job only when its copy takes at most `factor` times its run."""
import _path  # noqa: F401
from sites import follow_data, jobs, late, simulate

for factor in (0.05, 0.25, 1.0, 4.0):
    total = [0.0, 0.0, 0]
    for seed in range(1, 6):
        work = jobs(seed)
        placed, _, dollars = simulate(work, lambda job, f=factor: follow_data(job, f))
        total[0] += sum(late(work, placed)) / len(work) / 5
        total[1] += dollars / 5
        total[2] += sum(placed[j.id][0] != j.home for j in work)
    print(f"factor {factor:4.2f}: late {total[0]:4.1f} h, egress ${total[1]:7,.0f}, {total[2] / 5:5.1f} jobs moved")
