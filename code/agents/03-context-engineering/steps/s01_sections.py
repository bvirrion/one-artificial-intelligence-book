import textwrap

from lab.chat import load_tokenizer
from lab.context import agent_session, cost, total

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
session = agent_session(seed=1)  # GENERATED: 40 turns over the corpus, seeded
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY

print(textwrap.fill(session.rule.text, 90))
print(session.calls[5].text)
print(session.results[5].text[:80], "...")
print("turn  " + " ".join(f"{s.name:>9}" for s in session.sections(1)) + "    total")
for turn in (1, 10, 20, 25, 30, 40):
    sections = session.sections(turn)
    sizes = [sum(cost(tok, it) for it in s.items) for s in sections]
    n = total(tok, [it for s in sections for it in s.items])
    print(f"{turn:4}  " + " ".join(f"{x:9}" for x in sizes) + f" {n:8}")
