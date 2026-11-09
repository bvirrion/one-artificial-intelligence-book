"""Exercise 7: an alarm that reads only the measured reward, on the cached runs of three seeds with each sign."""
from lab.sft import cached


def alarm(curve, margin=0.5):
    """The first logged step whose measured reward is below the reward at step 0 by more than `margin`."""
    start = curve[0]["reward"]
    return next((row["step"] for row in curve if row["reward"] < start - margin), None)


print("seed  sign  first alarm  reward at 0  at 25  at 50")
for seed in (1, 2, 3):
    for sign in (1.0, -1.0):
        kw = {} if sign > 0 else {"steps": 200, "sign": -1.0}
        curve = [r for r in cached("lab.pocket:pocket_rlhf", seed=seed, **kw)["curve"] if r["step"] <= 200]
        print(f"{seed:4d}  {sign:+4.0f}  {alarm(curve)!s:>11}  {curve[0]['reward']:11.2f}  {curve[1]['reward']:5.2f}"
              f"  {curve[2]['reward']:5.2f}")
