"""Worked design: a home feed, and a slip of units (chapter 27)."""
from envelope import UnitError, q

DAY = 86_400_000  # copied from a latency sheet, where every time is in ms
users, actions, peak_over_mean, cpu_ms = 20e6, 8, 2.5, 40
rate = users * actions / DAY * peak_over_mean
print(f"plain floats: {rate:.2f} req/s at peak, {rate * cpu_ms / 1000 * 1.3:.2f} cores")
rate = q(users, "user") * q(actions, "req/user") / q(DAY, "ms") * peak_over_mean
cores = (rate * q(cpu_ms, "ms/req")).to("") * 1.3
print(f"with units:   {rate.to('req/s'):.2f} req/s at peak, {cores:.0f} cores")
try:
    print(q(1, "day") + q(cpu_ms, "ms/req"))
except UnitError as error:
    print(f"adding a day to {cpu_ms} ms a request: UnitError, {error}")
