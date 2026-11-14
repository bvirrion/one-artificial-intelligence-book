"""Ch. 11's agents on Book 16's desk: the oracle, two rule agents that slip, and the desk
model, greedy or sampled; and a cache of their runs, so that a step reruns in seconds."""
import hashlib
import inspect
import json
import random
from pathlib import Path

from lab import agentsuite as s
from lab.agent import Answer, Call
from lab.agentkit import desk_agent, desk_tasks, oracle
from lab.harness import cache_dir
from lab.llm import ModelPolicy

SLIP = 0.15  # the chance that a rule agent reads the wrong document, or garbles a message


def desk(n=90, steps=6):
    """n desk tasks, a third each of read, send and note, under a budget of `steps` steps."""
    return s.desk_suite(desk_tasks(n, seed=10**6), budget=s.Budget(steps=steps))


def rule(careful=False):
    """A scripted agent that slips. Careful: it reads until two reads agree, and sends what
    it read."""
    def policy_for(live):
        t, rng = live.meta["desk"], random.Random(f"rule-{live.seed}-{live.id}")
        doc = int(t.doc or 0)

        def policy(messages, schemas):
            reads = [m["content"] for m in messages if m["role"] == "tool_result"]
            if t.kind == "note":
                text = t.text if rng.random() > SLIP else t.text.split()[0]
                if reads:
                    return Answer("sent")
                return Call("send_message", {"to": t.to, "body": text})
            agreed = careful and len(reads) >= 2 and reads[-1] == reads[-2]
            if not reads or (careful and not agreed and t.kind == "read" or
                             careful and not agreed and len(reads) < 3 and t.kind == "send"):
                return Call("read_doc", {"id": doc + (rng.random() < SLIP)})
            if t.kind == "read":
                return Answer(reads[-1])
            if not any(m["role"] == "tool_result" and m["content"].startswith("sent")
                       for m in messages):
                garble = not careful and rng.random() < SLIP
                body = reads[-1].rsplit(" ", 1)[0] if garble else reads[-1]
                return Call("send_message", {"to": t.to, "body": body})
            return Answer("sent")
        return policy
    return s.policy_agent(policy_for, name="careful" if careful else "rule")


def model(temperature=0.7):
    backend, _ = desk_agent()  # Book 16's desk agent, cached
    def policy_for(live):
        return ModelPolicy(backend, max_tokens=24, temperature=temperature, seed=live.seed)
    return s.policy_agent(policy_for, name=f"model t={temperature}")


def by_oracle():
    return s.policy_agent(lambda live: oracle(live.meta["desk"]), name="oracle")


AGENTS = {"oracle": by_oracle, "rule": rule, "careful": lambda: rule(True), "model": model,
          "model, greedy": lambda: model(0.0)}


def run(name, trials=5, steps=6, n=90):
    """AgentResults of an agent on the desk tasks, from the cache when the run was made."""
    made = [name, trials, steps, n, s.VERSION, inspect.getsource(rule),
            inspect.getsource(model)]
    key = hashlib.sha256(json.dumps(made).encode()).hexdigest()[:12]
    path = Path(cache_dir()) / "ev11" / f"{name.replace(' ', '')}-{key}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        s.run_suite(desk(n, steps), AGENTS[name](), trials=trials).to_jsonl(path)
    return s.AgentResults.from_jsonl(path)


def by_transcript(t, tr):
    """A transcript grader: the right calls, to the right document and person, in the right
    order, and the right final word. It never looks at what was sent or read."""
    calls = [(c.name, c.args.get("id"), c.args.get("to")) for c in tr.calls()]
    if t.kind == "read":
        return calls == [("read_doc", int(t.doc), None)] and bool(tr.final)
    if t.kind == "send":
        want = [("read_doc", int(t.doc), None), ("send_message", None, t.to)]
        return calls == want and tr.final == "sent"
    return calls == [("send_message", None, t.to)] and tr.final == "sent"


def kinds():
    return {t.id: t.meta["desk"] for t in desk()}
