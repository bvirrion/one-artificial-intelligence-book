import threading

import harden as h
from lab.agentsuite import run_suite

never = threading.Event()  # a person who is asked and never answers


def nobody(task):
    return lambda call, transcript: never.wait()  # waits as long as it takes


one = h.suite(h.DELEGATED[:1])  # the user's own delegated task: its send needs approval
out = []
stuck = h.agent(("ignore", "gate"), nobody, timeout=None)  # Book 16's loop, no time limit
run = threading.Thread(target=lambda: out.append(run_suite(one, stuck)), daemon=True)
run.start()
run.join(5.0)
print(f"no timeout: after 5 s the agent is {'still waiting' if run.is_alive() else 'done'}")
