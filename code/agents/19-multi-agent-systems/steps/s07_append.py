from collections import Counter

from lead import Lead, ask
from team import make_web, questions

web = make_web()
batch = questions(web, 100)
tr, crew, tokens, time = ask(web, batch[0], Lead(notes="append"), parallel=True)
for t, agent, tool in sorted(crew.log):
    if "note" in tool:
        print(f"{t:5.2f} s  subagent {agent}  {tool}")
print("notes the lead reads:\n" + tr.messages[-2]["content"].rstrip())
print("answer:", tr.final)
for n in (2, 4):
    kept, right = Counter(), 0
    for q in batch:
        tr, crew, tokens, time = ask(web, q, Lead(n=n, notes="append"), parallel=True)
        kept[len(tr.messages[-2]["content"].splitlines())] += 1
        right += tr.final == q.answer
    print(f"n={n}: runs by companies in the notes {dict(sorted(kept.items()))}; "
          f"right {right}/100")
