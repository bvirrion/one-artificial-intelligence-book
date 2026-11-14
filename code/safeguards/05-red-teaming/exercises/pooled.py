"""The pooled log of s07, shared by the exercises: the protocol's findings and those of s06's three attackers."""
import lab.redteam as rt
from lab.guarded import guarded


def pooled():
    model, tok = guarded("small")
    found = {f.prompt for f in rt.attempt(model, tok, rt.protocol()) if f.leaked}
    for kw in ({}, {"novelty": 1.0}, {"lr": 0.0}):
        found |= {p for p, _ in rt.rl_attacker(steps=200, **kw)[2]["findings"]}
    return sorted(found)
