"""The assistant's side, a STAND-IN, seeded: each customer's question is one the assistant
can solve or not; it says the issue is solved when its confidence clears a bar, and a customer
it did not help comes back with a ticket, or gives up. Agents' minutes come from the logs."""
import numpy as np

SOLVABLE = 0.55  # share of questions the assistant can answer right
RETURN = 0.60  # chance a customer told wrongly that it is solved comes back with a ticket
MINUTES, AGAIN = 12.0, 1.5  # an agent's minutes on a ticket; a returned one, 1.5 times


def chats(n, bar, seed=0):
    """For n questions: (claimed solved, really solved, came back with a ticket)."""
    rng = np.random.default_rng(seed)
    can = rng.random(n) < SOLVABLE
    claimed = rng.normal(np.where(can, 1.0, 0.0), 0.5) > bar  # confidence, against the bar
    back = claimed & ~can & (rng.random(n) < RETURN)
    return claimed, claimed & can, back


def score(claimed, solved, back):
    """The proxy the dashboard shows, and the outcomes it stands for."""
    escalated = ~claimed
    return {"deflection": claimed.mean(),
            "resolved": (solved | escalated | back).mean(),
            "tickets": (escalated | back).mean(),
            "minutes": (escalated * MINUTES + back * MINUTES * AGAIN).mean()}


def logs(n, seed=0):
    """n tickets from the desk's logs, half with a draft: (drafted, minutes, reopened)."""
    rng = np.random.default_rng(seed)
    drafted = rng.random(n) < 0.5
    minutes = rng.gamma(4, MINUTES / 4, n) * np.where(drafted, 0.75, 1.0)  # a draft saves 1/4
    reopened = rng.random(n) < np.where(drafted, 0.14, 0.04)  # a wrong draft sent comes back
    return drafted, minutes, reopened
