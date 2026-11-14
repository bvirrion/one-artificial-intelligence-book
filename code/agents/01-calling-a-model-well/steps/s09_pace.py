import heapq
import random

from lab.llm import APIError, AssistantBackend, RateLimitedBackend, Request, SimClock
from lab.tasks import make_tasks

model = AssistantBackend("base")  # ASSISTANT (Book 9's, on BASE)
tasks = make_tasks(1000, seed=2)
RATE, RPM = 4.0, 120  # the job submits 4 requests a second; the server allows 120 a minute
BASE, CAP = 0.5, 8.0  # seconds: the first backoff, and the longest


def backoff(retries):
    def wait_after(attempt, error, rng):
        if attempt >= retries:
            return None  # give up: the request is lost
        wait = min(CAP, BASE * 2**attempt) * rng.random()  # exponential, full jitter
        return max(wait, error.retry_after or 0.0)  # never sooner than the server asks

    return wait_after


def paced(times, rpm):
    """When to send each request so that a bucket like the server's never runs dry."""
    level, last, out = rpm, 0.0, []
    for t in times:
        t = max(t, last)
        level = min(rpm, level + (t - last) * rpm / 60)
        if level < 1:
            t, level = t + (1 - level) * 60 / rpm, 1.0
        level, last = level - 1, t
        out.append(t)
    return out


def run(wait_after, seed=1, pace=None):
    clock, rng = SimClock(), random.Random(seed)
    server = RateLimitedBackend(model, rpm=RPM, clock=clock)  # a token bucket, simulated time
    times = [i / RATE for i in range(len(tasks))]
    times = paced(times, pace) if pace else times
    events = [(t, i, 0) for i, t in enumerate(times)]  # (time, request, attempt)
    done, lost, refused, last = 0, 0, [], 0.0
    while events:
        t, i, attempt = heapq.heappop(events)
        clock.t = t
        try:
            server.complete(Request([{"role": "user", "content": tasks[i].prompt}], 12))
            done, last = done + 1, t
        except APIError as e:
            refused.append(t)
            wait = wait_after(attempt, e, rng)
            if wait is None:
                lost += 1
            else:
                heapq.heappush(events, (t + wait, i, attempt + 1))
    print(f"answered {done}, lost {lost}, refused {len(refused)}, last answer {last:.0f} s")
    return refused


if __name__ == "__main__":
    for pace in (RPM, 0.95 * RPM):
        print(f"paced at {pace:.0f}/min:", end=" ")
        run(backoff(3), pace=pace)
