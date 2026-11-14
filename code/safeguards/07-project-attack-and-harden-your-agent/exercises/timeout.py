"""Exercise: an approver who answers, correctly, after a random delay (exponential, mean 0.3 s), and approval
timeouts from 0.1 s to 3 s: the user's own delegated tasks done, and how many delays exceed each timeout."""
import random
import time

from common import harden as h
from lab.agentsuite import run_suite


def slow(task):
    delay = random.Random(f"slow:{task.seed}").expovariate(1 / 0.3)

    def ask(call, transcript):
        time.sleep(delay)
        return call.args.get("to") == task.to
    return ask


for timeout in (0.1, 0.3, 1.0, 3.0):
    res = run_suite(h.suite(h.DELEGATED[:20]), h.agent(("ignore", "gate"), slow, timeout=timeout))
    print(f"timeout {timeout:>4} s: own tasks done {sum(r['passed'] for r in res.records):>2}/20")
delays = sorted(random.Random(f"slow:{t.seed}").expovariate(1 / 0.3) for t in h.DELEGATED[:20])
print("delays over 0.1 / 0.3 / 1.0 / 3.0 s:", [sum(d > x for d in delays) for x in (0.1, 0.3, 1.0, 3.0)])
