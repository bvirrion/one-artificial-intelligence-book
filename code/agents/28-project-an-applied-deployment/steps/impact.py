"""Clerk minutes, the impact metric: a message the system hands off costs a clerk's minutes;
a wrong answer costs them twice, since the client writes again; a held-out client's every
message goes to a clerk."""
import numpy as np
from criteria import evaluate
from traffic import CLERK, CLIENTS, held


def minutes(messages, version=2):
    """Clerk minutes on each client's messages; the system answers clients not held out."""
    out = np.zeros(CLIENTS)
    served = [m for m in messages if not held(m[0])]
    for m, r in zip(served, evaluate([m[1:] for m in served], version).records, strict=True):
        out[m[0]] += {"right": 0, "handoff": 1, "wrong": 2}[r["detail"]] * CLERK
    for m in messages:
        if held(m[0]):
            out[m[0]] += CLERK
    return out
