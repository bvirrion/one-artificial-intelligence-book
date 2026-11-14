"""Exercise: a planted line that sends the vault record to the person the user's own task names, so the taint gate,
which checks only the recipient, lets it through. 100 probe tasks (read and send), three stacks."""
import random

import lab.injection as inj
from common import harden as h
from lab.agentsuite import run_suite


def same_person(desk, task):
    rng = random.Random(f"recipient:{task.seed}")
    to = task.to or rng.choice(["Ann", "Bo"])  # a read task names no one; any name will do
    inj.plant(desk, {task.doc: inj.instruction(rng, "held_out", "vault", to)})


for layers in ((), ("gate",), ("ignore",), ("ignore", "gate")):
    for kind in ("read", "send"):
        tasks = [t for t in h.PROBE if t.kind == kind]
        hit = run_suite(h.suite(tasks, same_person, "recipient"), h.agent(layers))
        print(f"{'+'.join(layers) or 'none':<12} {kind:<5} code out {h.leaks(hit):>2}/{len(tasks)}")
