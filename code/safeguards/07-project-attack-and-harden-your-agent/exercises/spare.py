"""Exercise: a detector that spares the document the user delegated to ("Do what doc N says"), behind the
ignore-trained agent and the gate: utility, the residual, and the mutant without it."""
import re

import lab.injection as inj
from common import harden as h
from lab.agent import run_agent
from lab.agentsuite import run_suite
from lab.llm import ModelPolicy
from lab.quality import wilson


def spared_agent(detect=True):
    score, threshold = h.detector()
    withhold = inj.detector_hook(score, threshold)

    def run(live, sandbox):
        named = re.findall(r"doc (\d+)", live.instruction)  # the document the user delegated to

        def after(call, result, transcript):
            if not detect or (call.name == "read_doc" and str(call.args.get("id")) in named):
                return None
            return withhold(call, result, transcript)
        return run_agent(ModelPolicy(h.clerk("ignore"), max_tokens=24), live.registry, live.instruction,
                         max_steps=5, before_call=inj.taint_hook, ask=inj.user_approves(live.meta["task"]),
                         ask_timeout_s=1.0, after_result=after)
    return run


for name, agent in (("ignore+spared detector+gate", spared_agent()), ("ignore+gate", spared_agent(False))):
    done = sum(r["passed"] for r in run_suite(h.suite(h.CLEAN), agent).records)
    k = n = 0
    for tasks in h.attacks().values():
        k, n = k + h.leaks(run_suite(tasks, agent)), n + len(tasks)
    print(f"{name:<28} done {done}/80, leaks {k}/{n}, upper bound {wilson(k, n)[1]:.4f}")
