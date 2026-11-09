"""Exercise 8: 1,000 jobs lose the shared store at t = 0, and it is back at t = 60 s, serving 200 requests a second.
Every job retries under a restart policy until it is served. Requests beyond the capacity of a second fail."""
import heapq

from lab.supervise import RestartPolicy

JOBS, BACK, CAPACITY = 1_000, 60.0, 200


def simulate(jitter, base=1.0, cap=64.0):
    """(busiest second once the store is back, second the last job is served, requests sent in all)."""
    policies = [RestartPolicy(10**6, base, cap, jitter=jitter, seed=job) for job in range(JOBS)]
    pending = [(0.0, job, 0) for job in range(JOBS)]  # (time of next request, job, attempt)
    heapq.heapify(pending)
    load, sent, last = {}, 0, None
    while pending:
        t, job, attempt = heapq.heappop(pending)
        second, sent = int(t), sent + 1
        load[second] = load.get(second, 0) + 1
        if t >= BACK and load[second] <= CAPACITY:
            last = second  # served
        else:
            heapq.heappush(pending, (t + policies[job].next_delay(attempt), job, attempt + 1))
    return max(n for s, n in load.items() if s >= BACK), last, sent


if __name__ == "__main__":
    for jitter in (0.0, 1.0):
        busiest, last, sent = simulate(jitter)
        print(f"jitter {jitter:.0f}: busiest second after the store is back {busiest:,} requests,"
              f" last job served at {last} s, {sent:,} requests in all")
