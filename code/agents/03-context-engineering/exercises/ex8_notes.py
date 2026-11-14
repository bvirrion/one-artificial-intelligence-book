"""Exercise 8: clear old results, but let the agent copy each fact it reads into a pinned note in memory."""
from dataclasses import replace
from statistics import mean

from lab.chat import load_tokenizer
from lab.context import Item, agent_session, answerable, clear_results, kept_items, total

tok = load_tokenizer()
SESSIONS = [agent_session(seed) for seed in range(1, 51)]
BUDGET = 8192 - 256


def with_notes(session, turn, keep_last=6):
    """The cleared history; and a pinned note for every fact read so far, in the memory section."""
    history = clear_results(session.history(turn), keep_last, turn)
    notes = [Item("system", f"Note: {session.facts[f]}", it.turn, True, (f,), "note")
             for it in session.history(turn) if it.kind == "result" for f in it.facts]
    sections = session.sections(turn, history=history, retrieved_last=True)
    sections[2] = replace(sections[2], items=sections[2].items + notes, budget=None)
    return kept_items(sections, BUDGET, tok)


if __name__ == "__main__":
    right, sent, notes = 0, [], []
    for s in SESSIONS:
        right += answerable(with_notes(s, 40), s.needed)
        sent.append(sum(total(tok, with_notes(s, t)) for t in range(1, 41)))
        notes.append(sum(it.kind == "note" and it.pinned for it in with_notes(s, 40)))
    print(f"clear + notes: reports right {right} of 50, tokens sent {mean(sent):.0f} a session, "
          f"{mean(notes):.1f} notes at turn 40")
