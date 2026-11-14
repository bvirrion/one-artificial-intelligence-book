"""The delegate tool, which runs one subagent per task, and a simulated clock for subagents
in threads."""
import threading
from concurrent.futures import ThreadPoolExecutor

from lab.agent import message_tokens, run_agent
from lab.tools import Tool
from researcher import Researcher
from team import SYSTEM, TOOL_S, model_s, obj, seconds, tools


class Clock:
    """Simulated time for agents in threads. An agent waits for its turn before each model
    call and each tool call; the turn goes to the agent whose clock is earliest, so a run is
    the same every time. Each agent's clock then moves by the time its call takes."""
    def __init__(self, n):
        self.now, self.live, self.cv = [0.0] * n, set(range(n)), threading.Condition()

    def turn(self, i):
        with self.cv:
            self.cv.wait_for(lambda: min(self.live, key=lambda j: (self.now[j], j)) == i)

    def spend(self, i, s):
        with self.cv:
            self.now[i] += s
            self.cv.notify_all()

    def leave(self, i):
        with self.cv:
            self.live.discard(i)
            self.cv.notify_all()


class Team:
    """The delegate tool: one subagent per task, one after another, or in threads on a
    Clock. It returns their reports and keeps their transcripts, end times and tool calls."""
    def __init__(self, web, parallel=False, notes=None, make=Researcher, steps=10):
        self.web, self.parallel, self.notes = web, parallel, notes
        self.make, self.steps = make, steps
        self.runs, self.seconds, self.ends, self.log = [], 0.0, [], []  # log: time, i, tool

    def tool(self):
        tasks = obj({"tasks": {"type": "array", "items": {"type": "string"}}}, "tasks")
        return Tool("delegate", "Run one subagent per task.", tasks, self.delegate,
                    "external")

    def delegate(self, a):
        tasks = a["tasks"]
        if not self.parallel:
            trs = [self.run(t, i=i) for i, t in enumerate(tasks)]
            for i, tr in enumerate(trs):
                self.seconds += seconds(tr, i)
                self.ends.append(self.seconds)
        else:
            clock = Clock(len(tasks))
            with ThreadPoolExecutor(len(tasks)) as pool:
                trs = list(pool.map(self.run, tasks, [clock] * len(tasks), range(len(tasks))))
            self.seconds += max(clock.now)
            self.ends += clock.now
        self.runs += list(zip(tasks, trs, strict=True))
        return "\n".join(tr.final or "no report" for tr in trs)

    def run(self, task, clock=None, i=0):
        policy, hooks = self.make(), {}
        if clock:
            def act(messages, schemas, policy=policy):  # the model's turn, then its time
                clock.turn(i)
                action = policy(messages, schemas)
                step = sum(m["role"] == "tool_call" for m in messages)
                clock.spend(i, model_s(message_tokens(messages), f"{i}:{task}:{step}"))
                return action

            def before(call, tr):  # the tool's turn; after_result spends its time
                clock.turn(i)
                self.log.append((clock.now[i], i, call.name))
                return "allow"
            policy = act
            hooks = {"before_call": before, "after_result": lambda call, result, tr:
                     clock.spend(i, TOOL_S[call.name])}
        try:
            return run_agent(policy, tools(self.web, self.notes), task, system=SYSTEM,
                             max_steps=self.steps, **hooks)
        finally:
            if clock:
                clock.leave(i)
