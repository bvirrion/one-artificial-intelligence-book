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


def run(wait_after, seed=1):
    clock, rng = SimClock(), random.Random(seed)
    server = RateLimitedBackend(model, rpm=RPM, clock=clock)  # a token bucket, simulated time
    events = [(i / RATE, i, 0) for i in range(len(tasks))]  # (time, request, attempt)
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
    for retries in (3, 10):
        print(f"backoff, {retries:2} retries:", end=" ")
        run(backoff(retries))
