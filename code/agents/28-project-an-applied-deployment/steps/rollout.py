"""The rollout's stages and its gate: a client is in a stage by its hash, never if held out;
a stage goes on only if no agreed criterion is missed on the replies it sent."""
from criteria import evaluate, judge
from traffic import HOLDOUT, bucket, week

STAGES = ((2, 0.05), (3, 0.25), (4, 1.00))  # (week, share of the clients not held out)


def served(client, share):
    return HOLDOUT <= bucket(client) < HOLDOUT + share * (1 - HOLDOUT)


def stage(w, share, version=2):
    """The stage's messages answered by the system, its criteria, and the gate's decision."""
    sent = [m for m in week(w) if served(m[0], share)]
    rows = judge(evaluate([m[1:] for m in sent], version))
    missed = [r[0] for r in rows if r[5] == "missed"]
    return sent, rows, ("roll back: " + ", ".join(missed)) if missed else "go on"
