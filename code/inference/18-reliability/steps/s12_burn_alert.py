import numpy as np

OBJECTIVE, PER_MINUTE, DAYS = 0.999, 600, 30  # 99.9 % good; 10 requests a second; a month
rng = np.random.default_rng(12)
share = np.full(DAYS * 1440, 0.0002)  # a normal minute: 2 requests in 10,000 fail
FAULTS = {"fast": (10 * 1440 + 600, 60, 0.02), "slow": (20 * 1440, 2 * 1440, 0.003)}
for start, length, bad in FAULTS.values():  # an hour at 2 %, then two days at 0.3 %
    share[start:start + length] = bad
errors = rng.binomial(PER_MINUTE, share)


def burn(minutes):  # the burn rate over the last `minutes`, at the end of every minute
    window = np.convolve(errors, np.ones(minutes))[:len(errors)]
    seen = np.minimum(np.arange(1, len(errors) + 1), minutes) * PER_MINUTE
    return window / seen / (1 - OBJECTIVE)


RULES = {"page: 1 h and 5 min over 14.4": (burn(60) > 14.4) & (burn(5) > 14.4),
         "page: 6 h and 30 min over 6": (burn(360) > 6) & (burn(30) > 6),
         "ticket: 3 days and 6 h over 1": (burn(4320) > 1) & (burn(360) > 1),
         "naive: 5 min over 0.1 %": burn(5) > 1}
in_fault = np.zeros(len(errors), dtype=bool)
for start, length, _ in FAULTS.values():
    in_fault[start:start + length + 360] = True  # a fault and the six hours after it
print(f"the month: {errors.sum():,} failed of {PER_MINUTE * len(errors):,}; budget used "
      f"{errors.sum() / ((1 - OBJECTIVE) * PER_MINUTE * len(errors)):.0%}")
for name, firing in RULES.items():
    rises = np.flatnonzero(firing[1:] & ~firing[:-1]) + 1  # the minutes an alert starts
    after = {f: [m - s for m in rises if s <= m < s + n + 360]
             for f, (s, n, _) in FAULTS.items()}
    first = ", ".join(f"{f} fault after {a[0]} min" if a else f"{f} fault never"
                      for f, a in after.items())
    print(f"{name:30} {first}; {np.sum(~in_fault[rises])} alerts with no fault")
