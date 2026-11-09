"""Exercise 5: how long the patient scaler waits before a scale-down, on the waves, lag one minute."""
from _sim import scalers

ns = scalers()
print("hold (s)  late   launches  worker-hours")
for hold in (0.0, 60.0, 120.0, 180.0, 300.0, 900.0):
    s = ns["Patient"](hold=hold, lag=60)
    late, paid = ns["measure"](s, ns["WAVES"])
    print(f"{hold:8.0f} {late.mean():6.1%} {s.launches:9} {paid:13.2f}")
