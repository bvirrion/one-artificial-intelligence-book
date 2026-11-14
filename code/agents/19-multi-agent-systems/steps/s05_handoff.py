from textwrap import fill

from lead import Lead, ask, trial
from researcher import Researcher
from team import make_web, questions, summary

web = make_web()
batch = questions(web, 100)
short = lambda: Researcher(chars=90)  # noqa: E731  reports of at most 90 characters
tr, crew, tokens, time = ask(web, batch[0], Lead(ask="vague"), parallel=True, make=short)
for task, sub in crew.runs:
    print(f"task: {task}\n  report: {sub.final}")
print(fill(f"answer: {tr.final}", 92))
print(short().describe())
for how in ("vague", "exact"):
    total = trial(web, batch, Lead(ask=how), parallel=True, make=short)
    print(f"  ask={how}: {summary(total)}")
