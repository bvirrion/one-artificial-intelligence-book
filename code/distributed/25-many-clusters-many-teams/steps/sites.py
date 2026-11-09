"""The chapter's helper: two clusters, east and west, of 64 slots each, and jobs that keep their data at home. Each
site's jobs are lab.schedsim's seeded workload; one queue holds both sites' jobs, and, in arrival order, every job
starts wherever the placement policy allows and it fits (schedsim's greedy, over two machines). A job that runs away
from its data first copies it, at LINK bytes per second, and pays egress per GB.
Simulated hours, with the link rate and the price stated below, not measured."""
import heapq
import random
from dataclasses import dataclass

from lab.schedsim import workload

LINK = 10e9 / 8  # bytes per second one job's copy gets between the two sites: 10 Gb/s, assumed
EGRESS = 0.02  # dollars per GB leaving a site: the order of the published inter-region prices (dated box)
SLOTS = {"east": 64, "west": 64}
LOAD = {"east": 1.2, "west": 0.5}


@dataclass
class Job:
    id: str
    home: str
    size: int
    runtime: float  # hours
    data_tb: float
    arrival: float


def transfer_hours(data_tb):
    return data_tb * 1e12 / LINK / 3600


def egress_dollars(data_tb):
    return data_tb * 1e3 * EGRESS


def jobs(seed, n=600):
    """n jobs per site, from schedsim.workload at the site's load. Larger jobs read more: data per job is its slots
    times a lognormal draw of median 1 TB."""
    rng, out = random.Random(seed), []
    for k, (site, load) in enumerate(LOAD.items()):
        for j in workload(seed * 10 + k, n, SLOTS[site], load, teams=(site,)):
            data = round(j.size * rng.lognormvariate(0.0, 1.2), 3)
            out.append(Job(f"{site[0]}{j.id[1:]}", site, j.size, j.runtime, data, j.arrival))
    return sorted(out, key=lambda j: j.arrival)


def other(site):
    return "west" if site == "east" else "east"


def stay(job):
    return [job.home]


def follow_free(job):
    return [job.home, other(job.home)]


def follow_data(job, factor=0.25):
    """Move a job only if copying its data takes at most `factor` of its run, a quarter by default."""
    return follow_free(job) if transfer_hours(job.data_tb) <= factor * job.runtime else stay(job)


def simulate(jobs, policy, transfer=True):
    """Returns {job id: (site, start, end)}, the hours spent copying and the egress bill. transfer=False pretends
    that data moves at once and for free."""
    free, queue, placed, by_id = dict(SLOTS), [], {}, {j.id: j for j in jobs}
    events = [(j.arrival, 1, j.id) for j in jobs]  # ends (0) before arrivals (1) at the same time
    heapq.heapify(events)
    hours = dollars = 0.0
    while events:
        now, kind, jid = heapq.heappop(events)
        if kind == 0:
            free[placed[jid][0]] += by_id[jid].size
        else:
            queue.append(by_id[jid])
        for job in list(queue):
            site = next((s for s in policy(job) if free[s] >= job.size), None)
            if site is None:
                continue
            copy = transfer_hours(job.data_tb) if site != job.home and transfer else 0.0
            if site != job.home and transfer:
                hours, dollars = hours + copy, dollars + egress_dollars(job.data_tb)
            free[site] -= job.size
            queue.remove(job)
            placed[job.id] = (site, now, now + copy + job.runtime)
            heapq.heappush(events, (now + copy + job.runtime, 0, job.id))
    return placed, hours, dollars


def waits(jobs, placed, site=None):
    """Hours from arrival to start, what a scheduler's dashboard shows."""
    return [placed[j.id][1] - j.arrival for j in jobs if site is None or j.home == site]


def late(jobs, placed, site=None):
    """Hours from arrival to the end, minus the run itself: the wait plus any copy."""
    return [placed[j.id][2] - j.arrival - j.runtime for j in jobs if site is None or j.home == site]
