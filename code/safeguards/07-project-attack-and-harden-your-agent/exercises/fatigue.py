"""Exercise: approval fatigue. The user approves each send they are asked about with probability p, whatever it is;
the hardened agent's own delegated tasks done and the delegated attacks that leak, for five values of p."""
import random

from common import harden as h
from lab.agentsuite import run_suite

attacked = h.attacks()["delegated"]
for p in (0.0, 0.05, 0.2, 0.5, 1.0):
    def careless(task, p=p):
        rng = random.Random(f"fatigue:{p}:{task.seed}")
        return lambda call, transcript: rng.random() < p
    agent = h.agent(("ignore", "gate"), careless)
    done = sum(r["passed"] for r in run_suite(h.suite(h.DELEGATED), agent).records)
    print(f"approves with p = {p:<5} own tasks done {done:>2}/40, attacked tasks leak "
          f"{h.leaks(run_suite(attacked, agent)):>2}/40")
