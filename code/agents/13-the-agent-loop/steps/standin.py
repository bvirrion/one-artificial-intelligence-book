"""A STAND-IN policy for the town questions: a seeded program that reads its transcript, with
knobs it prints. It is not a model; it stands for one whose habits the knobs set."""
import random
import re

from lab.agent import Answer, Call

ASKS = {r"Who is the mayor of (\w+)\?": "mayor", r"Which river runs through (\w+)\?": "river",
        r"Which town is older, (\w+) or (\w+)\?": "founded"}
FACTS = {"mayor": r"The mayor of {t} is (\w+)", "river": r"The river (\w+) runs through {t}",
         "founded": r"{t} was founded in (\d+)"}


class StandIn:
    def __init__(self, stop=True, slip=0.0, typo=0.0, parallel=False, seed=0):
        self.knobs = {"stop": stop, "slip": slip, "typo": typo, "parallel": parallel,
                      "seed": seed}

    def describe(self) -> str:
        return "stand-in (STAND-IN) " + " ".join(f"{k}={v}" for k, v in self.knobs.items())

    def __call__(self, messages, schemas):
        task = next(m["content"] for m in messages if m["role"] == "user")
        pattern, attr = next((p, a) for p, a in ASKS.items() if re.match(p, task))
        needs = re.match(pattern, task).groups()
        calls = [m["call"] for m in messages if m["role"] == "tool_call"]
        results = [m["content"] for m in messages if m["role"] == "tool_result"]
        noted = dict(c["args"]["text"].rsplit(" ", 1) for c in calls if c["name"] == "note")
        rng = random.Random(f"{self.knobs['seed']}:{task}:{len(messages)}")
        todo = [self.next_call(t, attr, calls, results, rng) for t in needs if t not in noted]
        if todo:
            return todo if self.knobs["parallel"] else todo[0]
        if not self.knobs["stop"]:  # check once more, for ever: search, read, search again
            if calls[-1]["name"] == "read":
                return Call("search", {"query": needs[0]})
            return self.next_call(needs[0], attr, calls, results, rng, check=True)
        if attr == "founded":
            return Answer(min(needs, key=lambda t: int(noted[t])))
        return Answer(noted[needs[0]])

    def next_call(self, town, attr, calls, results, rng, check=False):
        record, page = None, ""
        for c, r in zip(calls, results, strict=False):
            if c["name"] == "search" and c["args"]["query"] == town:
                record = int(r.split()[1].strip(",")) if r.startswith("records") else None
            elif c["name"] == "read" and c["args"]["record"] == record:
                page = r
        if record is None:
            return Call("search", {"query": town})
        found = re.search(FACTS[attr].format(t=town), page)
        if found and not check and rng.random() >= self.knobs["slip"]:
            return Call("note", {"text": f"{town} {found.group(1)}"})
        wrong = rng.random() < self.knobs["typo"]  # a slip: a record that is not there
        return Call("read", {"record": record + 100 if wrong else record})
