"""Exercise 4: how often the queue scaler looks, on the spike, with a lag of one minute."""
from _sim import scalers

ns = scalers()
print("period (s)  late, outside  late, in spike  launches  worker-hours")
for period in (1.0, 10.0, 30.0, 60.0):
    ns["summary"](ns["QueueScaler"](period=period, lag=60), f"{period:10.0f}")
