"""The customer's traffic, a STAND-IN, seeded: 2,000 clients who each write to the help desk
at a rate of their own, a week at a time; its stage of the rollout is fixed by a hash."""
import zlib

import numpy as np
from client import message

CLIENTS, HOLDOUT = 2000, 0.10  # clients; the share never given the system
KEY = {"style": (1, 0, 0, 0), "mix": {"status": 0.8, "faq": 0.1, "other": 0.1}}  # 0 to 99
CLERK = 6.0  # a clerk's minutes on a message, read and answered


def bucket(client):
    """A number in [0, 1) fixed for each client: who is held out, and who is in each stage."""
    return zlib.crc32(f"client:{client}".encode()) % 10_000 / 10_000


def held(client):
    return bucket(client) < HOLDOUT


def rates(seed=0):
    return np.random.default_rng(seed).gamma(2, 0.5, CLIENTS)  # messages a week, mean 1


def week(w, seed=0):
    """Week w's messages: (client, text, kind, target), each client's count at its rate; the
    first 100 clients are key accounts, who write ids one way and ask mostly for status."""
    counts = np.random.default_rng([seed, w]).poisson(rates(seed))
    return [(c, *message(c, f"{w}:{i}", seed, **(KEY if c < 100 else {})))
            for c in range(CLIENTS) for i in range(counts[c])]
