from statistics import NormalDist

import numpy as np

GOOD, DROP = 0.80, 0.10  # 80 % of answers pass a quality check; the new version 72 %
RATE, ALPHA = 1.0, 0.05  # a request a second to the service; a one-sided test at 5 %
Z = NormalDist().inv_cdf(1 - ALPHA)
rng = np.random.default_rng(0)


def alarms(share, minutes, new, trials=4000):  # how often the test says the canary is worse
    n = RATE * 60 * minutes
    na, nb = round(n * share), round(n * (1 - share))
    a, b = rng.binomial(na, new, trials), rng.binomial(nb, GOOD, trials)
    pool = (a + b) / (na + nb)
    z = (b / nb - a / na) / np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    return (z > Z).mean()


if __name__ == "__main__":
    print("canary share  duration  canary requests  detects the drop  alarms on itself")
    for share in (0.01, 0.05, 0.25):
        for minutes in (10, 60, 360):
            n = round(RATE * 60 * minutes * share)
            print(f"{share:12.0%}  {minutes:5} min  {n:15}  "
                  f"{alarms(share, minutes, GOOD * (1 - DROP)):16.0%}  "
                  f"{alarms(share, minutes, GOOD):16.1%}")
    bad = GOOD * (1 - DROP)
    spread = GOOD * (1 - GOOD) + bad * (1 - bad)
    need = (Z + NormalDist().inv_cdf(0.9)) ** 2 * spread / (GOOD - bad) ** 2
    print(f"to detect it 9 times in 10 with equal arms: {need:.0f} requests in each")
