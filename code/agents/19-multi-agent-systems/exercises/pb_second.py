"""Weekend problem: is a second agent worth it? Each subagent alone, on the first or the
second page of results; the overlap; a model of success and tokens; success per token."""
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from crew import Team  # noqa: E402
from lab.agent import message_tokens, run_agent  # noqa: E402
from lead import ASK, LEAD, SAID, Lead, ask  # noqa: E402
from researcher import Researcher  # noqa: E402
from team import SYSTEM, make_web, questions, tools  # noqa: E402

web = make_web()
batch = questions(web, 100)
team = Team(web)
rows, fetched, again, overlap = [], 0, 0, 0  # rows: truth, report page 1, page 2, tokens 1, tokens 2
for q in batch:
    for c in q.companies:
        one, same = team.run(ASK["exact"].format(c)), team.run(ASK["exact"].format(c))
        two = team.run(ASK["exact"].format(c) + " Use results page 2.")
        rows.append((str(web.truth(c, "founded")), one.final, two.final,
                     one.input_tokens, two.input_tokens))
        urls = [{k.args["url"] for k in t.calls() if k.name == "fetch_page"}
                for t in (one, same, two)]
        fetched += len(urls[0])
        again, overlap = again + len(urls[0] & urls[1]), overlap + len(urls[0] & urls[2])
n = len(rows)


def year(report):
    m = SAID.search(report)
    return (m[1], int(m[3])) if m and m[3] else (None, 0)


p1 = sum(year(r1)[0] == t for t, r1, *_ in rows) / n
has2 = [r for r in rows if year(r[2])[0]]
p2 = sum(year(r2)[0] == t for t, _, r2, *_ in has2) / len(has2)
t1 = sum(r[3] for r in rows) / n
t2 = sum(r[4] for r in rows) / n
tr, crew, tokens, time = ask(web, batch[0], Lead())
lead_tokens = tr.input_tokens
print("Part I")
print(f"  page 1: right {p1:.3f} of {n} subagent runs, {t1:,.0f} input tokens each")
print(f"  page 2: a year found for {len(has2)} of {n}, right {p2:.3f}; {t2:,.0f} tokens each")
prompt = message_tokens([{"role": "system", "content": LEAD}])
print(f"  the lead: {lead_tokens:,} input tokens a question, its system prompt {prompt}")


def pooled(r1, r2):
    votes = Counter()
    for y, k in (year(r1), year(r2)):
        if y:
            votes[y] += k
    return votes.most_common(1)[0][0] if votes else None


p12 = sum(pooled(r1, r2) == t for t, r1, r2, *_ in rows) / n
sure = [r for r in rows if re.search(r"\((\d+) of \1 pages\)", r[1])]
doubt = [r for r in rows if r not in sure]
print("Part II")
print(f"  the same task twice: {again} of {fetched} pages fetched again; "
      f"page 1 and page 2: {overlap} pages in common")
print(f"  page 1 and page 2 pooled, weighed by pages: right {p12:.3f}")
print(f"  all pages agree on page 1: {len(sure)} of {n}, right "
      f"{sum(year(r[1])[0] == r[0] for r in sure) / len(sure):.3f}; the others right "
      f"{sum(year(r[1])[0] == r[0] for r in doubt) / len(doubt):.3f}, pooled "
      f"{sum(pooled(r[1], r[2]) == r[0] for r in doubt) / len(doubt):.3f}")
share = len(doubt) / n
plans = {"4 subagents": (p1, lead_tokens + 4 * t1),
         "8 subagents, pages": (p12, lead_tokens + 4 * (t1 + t2)),
         "4, then the doubtful again": (
             (sum(year(r[1])[0] == r[0] for r in sure) +
              sum(pooled(r[1], r[2]) == r[0] for r in doubt)) / n,
             lead_tokens * 1.5 + 4 * (t1 + share * t2))}
print("Part III: a question right if all four years are; tokens add up")
for name, (p, tokens) in plans.items():
    print(f"  {name:27} p={p:.3f}  p^4={p ** 4:.3f}  tokens {tokens:7,.0f}  "
          f"right per 100k tokens {p ** 4 * 100 / tokens * 1e3:.2f}")
print("Part IV: one agent, measured")
for reads in (1, 3):
    right = spent = 0
    for q in batch:
        tr = run_agent(Researcher(reads=reads, steps=40), tools(web), q.text, system=SYSTEM,
                       max_steps=40)
        right, spent = right + (tr.final == q.answer), spent + tr.input_tokens
    print(f"  {reads} page{'s' * (reads > 1)} a company: right {right}/100, "
          f"{spent / 100:7,.0f} tokens, right per 100k tokens {right / spent * 1e5:.2f}")
