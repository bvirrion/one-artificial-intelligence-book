from lab.chat import load_tokenizer
from lab.context import agent_session, clear_results, kept_items, total

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
session = agent_session(seed=1)  # GENERATED: 40 turns over the corpus, seeded
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY
KEEP = 6  # tool results of the last six turns stay whole


def seen(turn, clear):
    history = session.sections(turn)[-1].items
    if clear:
        history = clear_results(history, KEEP, turn)
    sections = session.sections(turn, history=history, retrieved_last=True)
    return kept_items(sections, BUDGET, tok)


print(seen(30, True)[6].text, "|", seen(30, True)[7].text)
for turn in (10, 20, 30, 40):
    row = []
    for clear in (False, True):
        items = seen(turn, clear)
        facts = {f for it in items for f in it.facts} - {"R"}
        row.append(f"{total(tok, items):5} tokens, facts {len(facts)}")
    stated = len({f for it in session.history(turn) for f in it.facts} - {"R"})
    print(f"turn {turn}: pinned {row[0]}; cleared {row[1]}; stated {stated}")
