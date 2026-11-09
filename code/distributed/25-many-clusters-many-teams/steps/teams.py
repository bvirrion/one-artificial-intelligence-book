"""Three teams on one 64-slot cluster, from lab.schedsim's workload: team a holds half the slots and asks for little,
b and c ask for much. Jobs save every half hour, so a stopped job loses at most that. Simulated hours."""
from lab.schedsim import Free, Job, fifo, greedy, simulate, workload

SLOTS, PRICE = 64, 2.0  # dollars per slot-hour: an assumed internal price
QUOTA = {"a": 32, "b": 16, "c": 16}
SIZES = {1: 0.5, 2: 0.2, 4: 0.15, 8: 0.1, 16: 0.05}


def jobs(seed, n=1200, load=0.84, teams=("a", "b", "b", "b", "c", "c", "c")):
    """n jobs asking for `load` of the 64 slots, each from a team drawn from `teams`: by default a asks for a seventh
    of that, b and c for three sevenths each."""
    return [Job(j.id, j.size, j.runtime, team=j.team, arrival=j.arrival, every=0.5)
            for j in workload(seed, n, SLOTS, load, teams=teams, sizes=SIZES, cap=48.0)]


def hard(work, quota):
    """Each team on its own slice of the cluster: results per team, and the slot-hours its slice held idle."""
    out = {}
    for team, slots in quota.items():
        mine = [j for j in work if j.team == team]
        r = simulate(mine, slots, greedy, window=max(j.arrival for j in work))
        out[team] = ([r.wait(j) for j in mine], slots * r.window - r.allocated)
    return out


def borrow(quota):
    """A policy for one shared pool. Within its quota a team's job has priority 1; beyond it, it borrows idle slots at
    priority 0, and with simulate(..., preempt=True) it is stopped when an owner needs the slots back. Borrowers start
    only when no owner is waiting."""
    def policy(queue, free, now=0.0, running=(), usage=None):
        held = {}
        for r in dict(running).values():
            held[r.job.team] = held.get(r.job.team, 0) + r.job.size
        for job in queue:  # in arrival order: a team's waiting jobs count against its quota one after another
            job.priority = int(held.get(job.team, 0) + job.size <= quota[job.team])
            held[job.team] = held.get(job.team, 0) + job.size * job.priority
        owners = [j for j in queue if j.priority]
        start = fifo(owners, free)
        if len(start) < len(owners):
            return start
        rest = Free.of(free)
        for job in start:
            rest.take(job)
        return start + greedy([j for j in queue if not j.priority], rest)
    return policy
