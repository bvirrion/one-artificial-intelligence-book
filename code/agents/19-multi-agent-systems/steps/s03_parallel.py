from lead import Lead, ask, trial
from team import make_web, questions, summary

web = make_web()
batch = questions(web, 100)
for parallel in (False, True):
    tr, crew, tokens, time = ask(web, batch[0], Lead(), parallel=parallel)
    ends = ", ".join(f"{t:.1f}" for t in crew.ends)
    print(f"parallel={parallel}: the subagents end at {ends} s; the answer at {time:.1f} s")
for parallel in (False, True):
    total = trial(web, batch, Lead(), parallel=parallel)
    print(f"parallel={parallel}, 100 questions\n  {summary(total)}")
