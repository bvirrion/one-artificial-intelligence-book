"""A new file: three placement policies, now paying for every copy, over five seeds: stay home, follow free slots,
and follow the data. The wait is what the scheduler shows; late adds the copy."""
from sites import follow_data, follow_free, jobs, late, simulate, stay, waits

for label, policy in (("stay", stay), ("follow free slots", follow_free), ("follow the data", follow_data)):
    total = [0.0] * 4
    for seed in range(1, 6):
        work = jobs(seed)
        placed, hours, dollars = simulate(work, policy)
        w, d = waits(work, placed), late(work, placed)
        for i, x in enumerate((sum(w) / len(w), sum(d) / len(d), hours, dollars)):
            total[i] += x / 5
    w, d, hours, dollars = total
    print(f"{label:17s} wait {w:4.1f} h, late {d:4.1f} h, copying {hours:5.0f} h, egress ${dollars:7,.0f}")
