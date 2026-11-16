"""The leak: pick the best of five randomised policies by their success on the robot, and
report that same success; then 100 fresh starts, used for nothing else, measure it again.
The honest version picks on the identified simulator and measures on the robot once."""
import identify
import sac
from randomise import ranges
from robot import real
from trials import success

FRESH = range(3000, 3100)
policies = [sac.trained(ranges(1), seed=seed) for seed in range(5)]
scores = [success(p, real()) for p in policies]
best = max(range(5), key=lambda k: scores[k])
shown = " ".join(f"{s:4.0%}" for s in scores)
print(f"on the robot's test starts: {shown}; best {best}")
again = success(policies[best], real(), FRESH)
print(f"seed {best} reported at {scores[best]:.0%}; on fresh starts {again:.0%}")
fresh = [success(p, real(), FRESH) for p in policies]
print(f"the five on fresh starts: {sum(fresh) / 5:.0%} on average")

found, _, _ = identify.fit(*identify.record(real()), lag=True)
bench = [success(p, found) for p in policies]
pick = max(range(5), key=lambda k: bench[k])
print(f"picked on the identified simulator: seed {pick}, {fresh[pick]:.0%} on fresh ones")
