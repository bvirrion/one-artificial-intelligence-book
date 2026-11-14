from collections import Counter

from lab.agent import run_agent
from lead import Lead, trial
from researcher import Researcher
from team import SYSTEM, facts_right, make_web, questions, seconds, tools

web = make_web()
batch = questions(web, 100)
rows = []
for reads in (1, 2, 3):
    total = Counter()
    for q in batch:
        tr = run_agent(Researcher(reads=reads, steps=40), tools(web), q.text, system=SYSTEM,
                       max_steps=40)
        total.update(right=tr.final == q.answer, facts=facts_right(tr.final, q.answer),
                     tokens=tr.input_tokens, time=seconds(tr))
    rows.append((f"one agent, {reads} page{'s' * (reads > 1)} a company", total))
for n, split in ((4, "same"), (8, "same"), (8, "pages")):
    rows.append((f"{n} subagents, split={split}", trial(web, batch, Lead(n=n, split=split),
                                                         parallel=True)))
print(f"{'':32} right  tokens a question  right per 100k tokens  seconds")
for name, t in rows:
    print(f"{name:32} {t['right']:5} {t['tokens'] / 100:17,.0f} "
          f"{t['right'] / t['tokens'] * 1e5:21.1f} {t['time'] / 100:8.1f}")
