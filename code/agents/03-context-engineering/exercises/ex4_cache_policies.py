"""Exercise 4: the prefix cache of s05 under each policy, the passages after the history."""
import hashlib

from lab.chat import load_tokenizer
from lab.context import POLICIES, agent_session, run_policy

tok = load_tokenizer()
session = agent_session(seed=1)
BUDGET, BT = 8192 - 256, 16


def keys(ids):
    out, h = [], ""
    for i in range(len(ids) // BT):
        h = hashlib.sha256((h + repr(ids[i * BT:(i + 1) * BT])).encode()).hexdigest()[:16]
        out.append(h)
    return out


if __name__ == "__main__":
    for policy in POLICIES:
        store, sent, hit, late_sent, late_hit = set(), 0, 0, 0, 0
        for turn, items in run_policy(session, policy, tok, BUDGET, seed=1):
            ids = tok.render([it.message() for it in items], open_reply=True)
            ks = keys(ids)
            n = next((i for i, k in enumerate(ks) if k not in store), len(ks)) * BT
            store.update(ks)
            sent, hit = sent + len(ids), hit + n
            if turn >= 25:
                late_sent, late_hit = late_sent + len(ids), late_hit + n
        print(f"{policy:9} sent {sent:6}, cached {hit / sent:5.1%}; from turn 25 {late_hit / late_sent:5.1%}")
