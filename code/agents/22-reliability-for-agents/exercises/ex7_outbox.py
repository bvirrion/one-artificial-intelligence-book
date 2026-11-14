"""Exercise 7: the mail service takes no key. 1,000 runs of ten invoices, each killed once at a
seeded step, before or after the step's call reaches the service; three ways to resume."""
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from lab.runcache import atomic_json  # noqa: E402
from runstate import Saving, resume  # noqa: E402
from services import Service  # noqa: E402


class Killed(Exception):
    pass


class MarkFirst(Saving):
    """At most once: a mail is written in the state as done before it is sent."""
    def __call__(self, messages, schemas):
        action = super().__call__(messages, schemas)
        if action.__class__.__name__ == "Call" and action.name == "mail":
            atomic_json({"run": self.run_id, "done": self.biller.done + 1, "steps": self.steps,
                         "rng": self.biller.rng.getstate(), "transcript": messages}, self.path)
        return action


def key(kind, inv, attempt):
    return f"run-7:{kind}:{inv}" if kind == "charge" else None  # no key for mail


totals = {}
for way in ("at least once", "at most once", "ask the service"):
    twice = missing = 0
    for seed in range(1000):
        rng, todo, service = random.Random(seed), invoices(10, seed), Service()
        at, before = rng.randint(1, 20), rng.random() < 0.5

        def die(call, tr, when, at=at, before=before):
            if when == before and len(tr.steps) + 1 == at:
                raise Killed
            return "allow"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.json"
            saver = (MarkFirst if way == "at most once" else Saving)(Biller(todo), path, "r")
            try:
                run_agent(saver, tools(service, key), "Bill.", max_steps=60,
                          before_call=lambda c, tr: die(c, tr, True),
                          after_result=lambda c, r, tr: die(c, tr, False) and None)
            except Killed:
                biller, _ = resume(path, todo, 0)
                if way == "ask the service" and biller.done < len(biller.plan):
                    kind, inv, _ = biller.plan[biller.done]
                    biller.done += kind == "mail" and service.count("mail", inv) > 0
                run_agent(biller, tools(service, key), "Bill.", max_steps=60)
        mails = [service.count("mail", inv) for inv, _ in todo]
        twice, missing = twice + sum(m > 1 for m in mails), missing + mails.count(0)
    print(f"{way:16}: {twice:3} mails sent twice, {missing:3} never sent")
