"""Worked design: a fraud check at checkout (chapter 27)."""
import numpy as np
from envelope import q

peak = q(1.2e6, "order") * q(1, "req/order") / q(1, "day") * 3.0
latency = q(20, "ms")  # the service's p50 inside its 50 ms share of checkout's 300 ms
print(f"peak {peak.to('req/s'):.1f} req/s; in flight at once (Little's law): "
      f"{(peak * latency).to('req'):.2f}")
orders = q(1.2e6, "order")
day = (orders * 0.995 * 0.01 * q(25, "usd/order")
       + orders * 0.005 * (1 - 0.8) * q(80 + 15, "usd/order"))
print(f"errors at 1 % of good orders blocked and 80 % of frauds caught: "
      f"${day.to('usd'):,.0f} a day")
DELAY_MEAN, DELAY_MAX = 20, 60  # days from a fraudulent order to its chargeback


def labelled(age_days):
    """Share of frauds already reported as chargebacks, by the order's age in days."""
    age = np.asarray(age_days, float)
    return np.where(age >= DELAY_MAX, 1.0, 1 - np.exp(-age / DELAY_MEAN))


for plan, ages in (("retrain weekly on the last 30 days", np.arange(0, 30)),
                   ("retrain weekly on days 60 to 150 back", np.arange(60, 150))):
    print(f"{plan:38s} frauds labelled as fraud in training: "
          f"{labelled(ages).mean():.2f}; the newest training order is {ages.min()} "
          "days old")
