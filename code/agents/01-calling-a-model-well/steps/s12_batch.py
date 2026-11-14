import os
import time
from concurrent.futures import ThreadPoolExecutor

from lab.llm import AssistantBackend, Client, FaultyBackend, Request, SystemClock
from lab.tasks import make_tasks

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})  # one core, threads included
tasks = make_tasks(400, seed=4)


class Timed:  # the model, with the time each call spends in it
    def __init__(self, inner):
        self.inner, self.name, self.seconds = inner, inner.name, []

    def complete(self, request):
        start = time.perf_counter()
        response = self.inner.complete(request)
        self.seconds.append(time.perf_counter() - start)
        return response


for workers in (1, 2, 4, 8):
    model = Timed(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
    # A stand-in for the network: 20 ms of real waiting before each call reaches the model.
    remote = FaultyBackend(model, latency_s=0.020, clock=SystemClock(), seed=0)
    client = Client(remote, clock=SystemClock())

    def call(task, client=client):
        return client.complete(Request([{"role": "user", "content": task.prompt}], 12)).text

    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        replies = list(pool.map(call, tasks))
    seconds = time.perf_counter() - start
    print(f"{workers} workers: {len(replies)} requests in {seconds:5.2f} s, "
          f"{len(replies) / seconds:5.1f} a second; model "
          f"{1000 * sum(model.seconds) / len(model.seconds):4.1f} ms a call")
