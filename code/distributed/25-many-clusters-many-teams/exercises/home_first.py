"""Exercise 8: who pays for the global queue? West's own jobs, east's, under stay and follow the data; then with a
rule that, at every moment, starts every job that fits at home before any job is placed away; then with that rule
and at most 16 of a site's slots lent at once."""
import heapq

import _path  # noqa: F401
from sites import SLOTS, follow_data, jobs, simulate, stay, transfer_hours


def home_first(jobs, policy, cap=None):
    """sites.simulate with two passes at each event: home placements first, then placements away, with at most `cap`
    slots of a site lent at once."""
    free, queue, placed, by_id = dict(SLOTS), [], {}, {j.id: j for j in jobs}
    lent = {s: 0 for s in SLOTS}
    events = [(j.arrival, 1, j.id) for j in jobs]
    heapq.heapify(events)
    while events:
        now, kind, jid = heapq.heappop(events)
        if kind == 0:
            site = placed[jid][0]
            free[site] += by_id[jid].size
            lent[site] -= by_id[jid].size * (site != by_id[jid].home)
        else:
            queue.append(by_id[jid])
        for away in (False, True):
            for job in list(queue):
                site = next((s for s in policy(job) if (s != job.home) == away and free[s] >= job.size
                             and (not away or cap is None or lent[s] + job.size <= cap)), None)
                if site is None:
                    continue
                end = now + (transfer_hours(job.data_tb) if away else 0.0) + job.runtime
                free[site] -= job.size
                lent[site] += job.size * away
                queue.remove(job)
                placed[job.id] = (site, now, end)
                heapq.heappush(events, (end, 0, job.id))
    return placed


for label, run in (("stay", lambda w: simulate(w, stay)[0]), ("follow the data", lambda w: simulate(w, follow_data)[0]),
                   ("follow the data, home first", lambda w: home_first(w, follow_data)),
                   ("home first, 16 slots lent", lambda w: home_first(w, follow_data, cap=16))):
    total = {"east": 0.0, "west": 0.0}
    for seed in range(1, 6):
        work = jobs(seed)
        placed = run(work)
        for site in total:
            mine = [placed[j.id][2] - j.arrival - j.runtime for j in work if j.home == site]
            total[site] += sum(mine) / len(mine) / 5
    print(f"{label:27s}: east's jobs late {total['east']:5.2f} h, west's {total['west']:5.2f} h")
