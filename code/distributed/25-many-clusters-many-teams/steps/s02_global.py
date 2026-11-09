"""A new file: one queue over both clusters. A job starts wherever there is room, as if its data were everywhere."""
from lab.schedsim import quantile
from sites import follow_free, jobs, simulate, stay, waits

work = jobs(seed=1)
for label, policy in (("two queues", stay), ("one global queue", follow_free)):
    placed, _, _ = simulate(work, policy, transfer=False)
    w = waits(work, placed)
    away = sum(placed[j.id][0] != j.home for j in work)
    print(f"{label:17s} mean wait {sum(w) / len(w):5.1f} h, 90th percentile {quantile(w, 0.9):5.1f} h,"
          f" {away} jobs away")
