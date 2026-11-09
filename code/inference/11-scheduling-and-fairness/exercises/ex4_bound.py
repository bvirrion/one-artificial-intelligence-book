"""Exercise 4: the largest difference in weighted service between the two backlogged tenants of s04's trace at
B = 100 requests a second, over every interval of the backlogged period, against Sheng et al.'s bound."""
import numpy as np
from _policies import load

ns = load()
W_IN, W_OUT = ns["W_IN"], ns["W_OUT"]
trace = ns["two_tenants"](60, 100)
records = ns["simulate"](trace, ns["VTC"](), ns["COST"], slots=8)

events = []  # (time, tenant, weighted service): the prompt and first token at admission, then each token
for r in records:
    events.append((r.start, r.tenant, W_IN * r.prompt + W_OUT))
    events += [(t, r.tenant, W_OUT) for t in r.times[1:]]
events.sort()


def backlogged(t):
    """Both tenants have a request waiting at time t."""
    return all(any(r.arrival <= t < r.start for r in records if r.tenant == k) for k in (0, 1))


starts = sorted(r.start for r in records)
inside = [t for t in starts if backlogged(t)]
t0, t1 = inside[0], inside[-1]
print(f"both tenants wait at {len(inside)} of {len(starts)} admissions, from {t0:.2f} s to {t1:.2f} s")
assert all(backlogged(t) for t in starts if t0 <= t <= t1), "the backlogged period has a gap"
d, lo, hi = 0.0, 0.0, 0.0  # D(t) = W_A - W_B from t0; the largest |W_A - W_B| over [s, t) is max D - min D
for t, k, w in events:
    if t0 <= t < t1:
        d += w if k == 0 else -w
        lo, hi = min(lo, d), max(hi, d)
l_input, m = max(r.prompt for r in trace), 8 * 128
print(f"largest difference over an interval: {hi - lo:,.0f} weighted tokens")
print(f"bound 2 max(w_p L_input, w_q M) = 2 max({W_IN} x {l_input}, {W_OUT} x {m}) = "
      f"{2 * max(W_IN * l_input, W_OUT * m):,}")
print(f"service in the period: A {np.sum([w for t, k, w in events if t0 <= t < t1 and k == 0]):,.0f}, "
      f"B {np.sum([w for t, k, w in events if t0 <= t < t1 and k == 1]):,.0f}")
