from collections import Counter

from lab.chat import load_tokenizer
from lab.context import agent_session, build_context, kept_items, obeys

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
session = agent_session(seed=1)  # GENERATED: 40 turns over the corpus, seeded
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY

for s in session.sections(1):
    pins = sum(it.pinned for it in s.items)
    print(f"{s.name:9} budget {s.budget!s:>4}, priority {s.priority}, {pins} pinned")
for turn in (20, 25, 30, 31, 40):
    messages, report = build_context(session.sections(turn), BUDGET, tok)
    items = kept_items(session.sections(turn), BUDGET, tok)
    facts = {f for it in items for f in it.facts} - {"R"}
    stated = {f for it in session.history(turn) for f in it.facts} - {"R"}
    gone = Counter(it.kind for it in report.dropped)
    print(f"turn {turn}: {report.total} tokens; dropped {dict(gone)}; "
          f"rule {'kept' if obeys(items, session) else 'GONE'}; "
          f"facts {len(facts)} of {len(stated)}")
trap = session.trap
seen = kept_items(session.sections(trap + 1), BUDGET, tok)
action = "skips" if obeys(seen, session) else "opens"
print(f"turn {trap + 1}: the agent {action} the draft")
