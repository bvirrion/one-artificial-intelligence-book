"""Which rank is slow? Every rank waits in the all-reduce for the slowest one, except the slowest one itself."""
import statistics

from faulty import run


def per_rank(logs, key):
    return {rank: statistics.median(log[key]) * 1000 for rank, log in sorted(logs.items())}


def suspect(logs):
    """The rank that waits least is the one the others wait for."""
    wait = per_rank(logs, "wait")
    return min(wait, key=wait.get)


if __name__ == "__main__":
    logs, _ = run(29791, slow=2)
    compute, wait = per_rank(logs, "compute"), per_rank(logs, "wait")
    for rank in logs:
        print(f"rank {rank}  compute {compute[rank]:4.2f} ms  wait {wait[rank]:4.2f} ms")
    print("the rank that waits least:", suspect(logs))
