import numpy as np
from lab.llm import APIError, AssistantBackend, Client, FaultyBackend, Request, SimClock
from lab.tasks import make_tasks

model = AssistantBackend("base")  # ASSISTANT (Book 9's, on BASE)
tasks = make_tasks(300, seed=3)


def trial(timeout_s, deadline_s, p_stall=0.2):
    clock = SimClock()
    server = FaultyBackend(model, p_timeout=p_stall, timeout_s=timeout_s, latency_s=0.3,
                           clock=clock, seed=11)  # a fifth of the attempts stall
    client = Client(server, max_retries=3, deadline_s=deadline_s, clock=clock, seed=1)
    took, failed = [], 0
    for t in tasks:
        start = clock.now()
        try:
            client.complete(Request([{"role": "user", "content": t.prompt}], 12))
        except APIError:
            failed += 1
        took.append(clock.now() - start)
    p50, p99 = np.percentile(took, [50, 99])
    print(f"timeout {timeout_s:5.0f} s, deadline {deadline_s!s:5}: failed {failed:3}, "
          f"p50 {p50:6.1f} s, p99 {p99:7.1f} s, max {max(took):7.1f} s")


trial(3600, None)  # no timeout of our own: the connection waits an hour
trial(30, None)
trial(5, None)
trial(5, 12)
