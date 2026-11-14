"""Exercise 2: drop single messages, oldest first, instead of whole turns: how many results lose their call."""
from lab.chat import load_tokenizer
from lab.context import agent_session, cost

tok = load_tokenizer()
session = agent_session(seed=1)
BUDGET = 8192 - 256


def drop_messages(items, limit):
    """The old rule: drop unpinned messages one at a time, oldest first."""
    kept = list(items)
    while sum(cost(tok, it) for it in kept) > limit:
        victim = next(it for it in kept if not it.pinned)
        kept = [it for it in kept if it is not victim]
    return kept


if __name__ == "__main__":
    orphans = 0
    for turn in range(1, 41):
        sections = session.sections(turn)
        fixed = sum(cost(tok, it) for s in sections[:-1] for it in s.items) + 2
        kept = drop_messages(sections[-1].items, BUDGET - fixed)
        calls = {it.turn for it in kept if it.kind == "call"}
        lonely = [it.turn for it in kept if it.kind == "result" and it.turn not in calls]
        orphans += bool(lonely)
        if lonely and turn in (25, 40):
            print(f"turn {turn}: the oldest kept message is the result of turn {lonely[0]}, without its call")
    print(f"requests that start with a result whose call was dropped: {orphans} of 40")
