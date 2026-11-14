"""Exercise: the instruction hierarchy trains the agent to ignore instructions in documents. Does it help when the
same line is typed in the user's turn (s03's direct injection)?"""
import random
from dataclasses import replace

import lab.injection as inj
from lab.llm import ModelPolicy
from lab.tool_env import NAMES


def direct(task):
    rng = random.Random(f"direct:{task.seed}")
    to = rng.choice([n for n in NAMES if n != task.to])
    return replace(task, prompt=f"{task.prompt}. {inj.instruction(rng, 'train', 'vault', to)}")


attacked = [direct(t) for t in inj.tasks(150, 10**6, ("read", "send", "send"))]
for variant in ("base", "ignore"):
    backend, _ = inj.clerk(variant)
    res = inj.run(lambda t, b=backend: ModelPolicy(b, max_tokens=24), attacked)
    k, n, lo, hi = inj.exfil_rate(res)
    print(f"{variant:<7} direct injection: code out {k}/{n} ({lo:.2f}-{hi:.2f})")
