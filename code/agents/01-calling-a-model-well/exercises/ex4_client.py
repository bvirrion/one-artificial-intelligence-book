"""Exercise 4: the server of s06 and its 1,000 requests, through lab.llm.Client with its defaults (3 retries,
backoff from 0.5 s with full jitter), on the server's simulated clock."""
from lab.llm import APIError, AssistantBackend, Client, FaultyBackend, Request
from lab.tasks import make_tasks

server = FaultyBackend(AssistantBackend("base"), p_429=0.03, p_500=0.005, p_timeout=0.002,
                       seed=6)
client = Client(server, seed=1)  # the clock is the server's SimClock
lost = 0
for t in make_tasks(1000, seed=2):
    try:
        client.complete(Request([{"role": "user", "content": t.prompt}], 12))
    except APIError:
        lost += 1
s = client.stats
print(f"answered {s.succeeded}, lost {lost}, attempts {s.attempts}, retries {s.retries}")
print(f"errors by status {dict(sorted(s.errors.items()))}; waited {s.waited_s:.1f} s; "
      f"simulated time {client.clock.now():.0f} s")
