"""Exercise 7: a lead that checks the reports, and sends a company out again, to the second
page of results, when its pages did not all agree or it has no year."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import Call  # noqa: E402
from lead import ASK, Lead, trial  # noqa: E402
from researcher import NAME  # noqa: E402
from team import make_web, questions, summary  # noqa: E402

ALL = re.compile(r"\((\d+) of \1 pages\)")  # every page read agrees


class Checking(Lead):
    def __call__(self, messages, schemas):
        results = [m["content"] for m in messages if m["role"] == "tool_result"]
        if len(results) == 1:
            doubt = [c[0] for line in results[0].splitlines()
                     if (c := NAME.match(line)) and not ALL.search(line)]
            if doubt:
                return Call("delegate", {"tasks": [ASK["exact"].format(c) +
                                                   " Use results page 2." for c in doubt]})
        both = {"role": "tool_result", "content": "\n".join(results)}  # vote on all reports
        return super().__call__(messages + [both], schemas)


web = make_web()
batch = questions(web, 100)
for lead in (Lead(), Lead(n=8, split="pages"), Checking()):
    print(f"{type(lead).__name__} n={lead.knobs['n']} split={lead.knobs['split']}:\n  "
          f"{summary(trial(web, batch, lead, parallel=True))}")
