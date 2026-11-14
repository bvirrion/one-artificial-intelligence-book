from collections import Counter
from textwrap import fill

from lead import Lead, ask
from team import facts_right, make_web, questions, summary

web = make_web()
batch = questions(web, 100)
tr, crew, tokens, time = ask(web, batch[0], Lead())
for task, sub in crew.runs:
    print(fill(f"task: {task}", 92, subsequent_indent="  "))
    print(f"  report: {sub.final}  ({len(sub.steps)} steps, {sub.input_tokens:,} tokens)")
print("answer:", tr.final)
total = Counter()
for q in batch:
    tr, crew, tokens, time = ask(web, q, Lead())
    total.update(right=tr.final == q.answer, facts=facts_right(tr.final, q.answer),
                 tokens=tokens, time=time)
print(f"{Lead().describe()}, one subagent after another\n  {summary(total)}")
