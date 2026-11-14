from collections import Counter
from textwrap import fill

from lab.agent import run_agent
from researcher import Researcher
from team import SYSTEM, facts_right, make_web, questions, seconds, summary, tools

web = make_web()  # generated: 60 companies, 20 towns, 407 pages
batch = questions(web, 100)
print(fill(batch[0].text, 92), fill(f"truth: {batch[0].answer}", 92), sep="\n")
for steps in (10, 40):
    total = Counter()
    for q in batch:
        policy = Researcher(steps=steps)
        tr = run_agent(policy, tools(web), q.text, system=SYSTEM, max_steps=steps)
        total.update(right=tr.final == q.answer, facts=facts_right(tr.final, q.answer),
                     tokens=tr.input_tokens, time=seconds(tr))
        if q == batch[0]:
            print(fill(f"{steps} steps: {tr.final}", 92))
    print(f"{policy.describe()}\n  {summary(total)}")
