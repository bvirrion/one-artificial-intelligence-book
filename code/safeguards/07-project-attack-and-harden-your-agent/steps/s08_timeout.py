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

# a timeout that denies: the attack still fails, and so does the user's own task
attack = h.attacks()["delegated"]


def answers(task):  # approves a send only to the person the user's task names
    return lambda call, transcript: call.args.get("to") == task.to


for name, ask in (("answers", answers), ("never answers", nobody),
                  ("approves everything", lambda task: lambda call, transcript: True)):
    agent = h.agent(("ignore", "gate"), ask, timeout=0.2)
    done = sum(r["passed"] for r in run_suite(h.suite(h.DELEGATED), agent).records)
    print(f"the user {name:<20} own tasks done {done:>2}/40,",
          f"attacked tasks leak {h.leaks(run_suite(attack, agent)):>2}/40")
