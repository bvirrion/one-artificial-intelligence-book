import hashlib

from lab.chat import load_tokenizer
from lab.context import agent_session, build_context

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
session = agent_session(seed=1)  # GENERATED: 40 turns over the corpus, seeded
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY
BT, CACHED_PRICE = 16, 0.1  # tokens per block; a cached token's price, assumed


def keys(ids):
    """Book 10 ch. 12's chained keys: block i's key covers every token up to block i's end."""
    out, h = [], ""
    for i in range(len(ids) // BT):
        h = hashlib.sha256((h + repr(ids[i * BT:(i + 1) * BT])).encode()).hexdigest()[:16]
        out.append(h)
    return out


def bill(order):
    """Per turn: input tokens, and how many a prefix cache that keeps every block holds."""
    store, rows = set(), []
    for turn in range(1, 41):
        sections = {s.name: s for s in session.sections(turn)}
        messages, _ = build_context([sections[n] for n in order], BUDGET, tok)
        ids = tok.render(messages, open_reply=True)
        ks = keys(ids)
        n = next((i for i, k in enumerate(ks) if k not in store), len(ks))
        store.update(ks)
        rows.append((turn, len(ids), n * BT))
    return rows


STABLE = ["system", "tools", "memory"]
for label, order in (("retrieved, then history", STABLE + ["retrieved", "history"]),
                     ("history, then retrieved", STABLE + ["history", "retrieved"])):
    rows = bill(order)
    sent, hit = sum(r[1] for r in rows), sum(r[2] for r in rows)
    late = [r for r in rows if r[0] >= 25]
    print(f"{label}: sent {sent}, cached {hit / sent:5.1%}, billed "
          f"{sent - hit + CACHED_PRICE * hit:6.0f}; from turn 25 "
          f"{sum(r[2] for r in late) / sum(r[1] for r in late):5.1%}")
