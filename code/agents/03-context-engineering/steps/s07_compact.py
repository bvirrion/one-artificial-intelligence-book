from dataclasses import replace

from lab.chat import load_tokenizer
from lab.context import StandInSummariser, agent_session, compact, kept_items, obeys, total

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
session = agent_session(seed=1)  # GENERATED: 40 turns over the corpus, seeded
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY
KEEP, TRIGGER = 6, 0.8 * BUDGET  # six turns stay whole; compact past 80 % of the budget


def run(pin, seed):
    """The session, compacting when a request passes TRIGGER; the rule pinned or not."""
    summarise = StandInSummariser(session.facts, keep=0.8, seed=seed)
    history, compactions, action = [replace(session.rule, pinned=pin)], [], None
    for turn in range(1, session.turns + 1):
        if turn > 1:
            history += [session.calls[turn - 1], session.results[turn - 1]]
        sections = session.sections(turn, history=history, retrieved_last=True)
        if total(tok, [it for s in sections for it in s.items]) > TRIGGER:
            history = compact(history, summarise, KEEP, turn)
            compactions.append(turn)
        sections = session.sections(turn, history=history, retrieved_last=True)
        seen = kept_items(sections, BUDGET, tok)
        if turn == session.trap + 1:
            action = "skips" if obeys(seen, session) else "opens"
    return summarise, history, compactions, action


for pin in (False, True):
    summarise, history, compactions, action = run(pin, seed=2)
    summary = next(it for it in history if it.kind == "summary")
    print(f"rule pinned: {pin}; {summarise.describe()}")
    print(f"  compacted at turns {compactions}; last summary "
          f"{len(tok.encode(summary.text))} tokens, facts {list(summary.facts)}")
    print(f"  turn {session.trap + 1}: the agent {action} the draft")
lost = sum(run(False, seed)[3] == "opens" for seed in range(100))
print(f"rule not pinned, 100 summariser seeds: the agent opens the draft {lost} times")
