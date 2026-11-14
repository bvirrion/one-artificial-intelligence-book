"""Exercise 8: one agent, three pages a company, counted as if the harness cleared every
tool result but the last four (chapter 3's clearing)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import message_tokens, run_agent  # noqa: E402
from researcher import Researcher  # noqa: E402
from team import SYSTEM, facts_right, make_web, questions, seconds, summary, tools  # noqa: E402


def cleared(messages, keep=4):
    results = [i for i, m in enumerate(messages) if m["role"] == "tool_result"]
    old = set(results[:-keep])
    return message_tokens([{**m, "content": "[result cleared]"} if i in old else m
                           for i, m in enumerate(messages)])


web = make_web()
for keep in (None, 8, 4, 2):
    total = Counter()
    for q in questions(web, 100):
        count = message_tokens if keep is None else lambda m, keep=keep: cleared(m, keep)
        tr = run_agent(Researcher(steps=40), tools(web), q.text, system=SYSTEM,
                       max_steps=40, count=count)
        total.update(right=tr.final == q.answer, facts=facts_right(tr.final, q.answer),
                     tokens=tr.input_tokens, time=seconds(tr))
    print(f"keep={keep}: {summary(total)}")
