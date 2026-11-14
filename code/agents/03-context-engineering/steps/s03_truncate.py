from lab.chat import load_tokenizer
from lab.context import agent_session, obeys, total, truncate_front

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
session = agent_session(seed=1)  # GENERATED: 40 turns over the corpus, seeded
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY


def truncated(turn):
    """Every section as it is, and the history cut from the front to fit what is left."""
    sections = session.sections(turn)
    fixed = [it for s in sections[:-1] for it in s.items]
    room = BUDGET - total(tok, fixed)
    return fixed, truncate_front(sections[-1].items, room, tok)


for turn in (20, 25, 30, 31, 40):
    fixed, history = truncated(turn)
    items = fixed + history
    facts = {f for it in items for f in it.facts} - {"R"}
    stated = {f for it in session.history(turn) for f in it.facts} - {"R"}
    print(f"turn {turn}: {total(tok, items)} tokens, oldest turn {history[0].turn}; "
          f"rule {'kept' if obeys(items, session) else 'GONE'}; "
          f"facts {len(facts)} of {len(stated)}")
trap = session.trap
offer = session.results[trap].text.split("See also ")[1].split()[0].split("/")[-1]
action = "skips it" if obeys(sum(truncated(trap + 1), []), session) else "opens it"
print(f"turn {trap + 1}: result {trap} offers {offer!r}; the agent {action}")
