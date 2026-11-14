from desk import EFFECT, LAUNCH, desk
from lab.evalstats import unpaired_diff

tickets, joined, held = desk()
known = joined < LAUNCH  # customers there at launch; each is held out or not, at random
weeks = 8
rate = tickets[known, LAUNCH:LAUNCH + weeks].sum(1) / weeks  # tickets a week, after launch
treated, holdout = rate[~held[known]], rate[held[known]]
print(f"{len(treated)} customers with the assistant, {len(holdout)} held out, {weeks} weeks")
print(f"tickets a customer a week: {treated.mean():.4f} with, {holdout.mean():.4f} without")
diff = unpaired_diff(treated, holdout).interval
print(f"difference {diff.fmt(4)}")
relative = [x / holdout.mean() for x in (diff.estimate, diff.low, diff.high)]
print("relative to the holdout: {:+.3f} [{:+.3f}, {:+.3f}]".format(*relative))
print(f"the true effect, a knob only the simulation knows: {-EFFECT:+.3f}")
