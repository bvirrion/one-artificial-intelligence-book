import numpy as np

CLIENTS, FAIL, BASE = 1000, 0.5, 0.5  # clients failed at one moment; half of each retry fails
rng = np.random.default_rng(6)


def retries(jitter):  # when each retry is sent: after 1, 2 and 4 s, or a random part of each
    t, live, sent = np.zeros(CLIENTS), np.ones(CLIENTS, dtype=bool), []
    for k in (1, 2, 3):
        wait = BASE * 2**k
        t = t + (rng.uniform(0.0, wait, CLIENTS) if jitter else wait)
        sent.append(t[live])
        live &= rng.random(CLIENTS) < FAIL  # still failing: it will retry again
    return np.concatenate(sent)


for name, jitter in (("no jitter", False), ("full jitter", True)):
    counts = np.histogram(retries(jitter), bins=16, range=(0.0, 8.0))[0]
    print(f"{name}: retries in each half second from 0 to 8 s, busiest {counts.max()}")
    print("  " + " ".join(f"{c:4}" for c in counts))
