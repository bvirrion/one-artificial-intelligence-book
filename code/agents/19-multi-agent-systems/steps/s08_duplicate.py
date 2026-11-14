from collections import Counter
from textwrap import fill

from lead import Lead, ask
from team import facts_right, make_web, questions, summary

web = make_web()
batch = questions(web, 100)
print(fill(Lead(n=8, split="pages").plan(list(batch[0].companies))[4], 92))
for split in ("same", "pages"):
    total = Counter()
    for q in batch:
        tr, crew, tokens, time = ask(web, q, Lead(n=8, split=split), parallel=True)
        urls = [c.args["url"] for _, sub in crew.runs for c in sub.calls()
                if c.name == "fetch_page"]
        total.update(right=tr.final == q.answer, facts=facts_right(tr.final, q.answer),
                     tokens=tokens, time=time, fetched=len(urls), distinct=len(set(urls)))
    print(f"n=8, split={split}: {total['fetched'] / 100:.1f} pages fetched a question, "
          f"{total['distinct'] / 100:.1f} of them distinct\n  {summary(total)}")
