"""The test set, with f and o frozen from the development set: each point's prediction and
error, the median and worst, and the acceptance test's verdict."""
from statistics import median

from acceptance import accept, fit
from points import dev, test
from throughput import error, predict

f, o = fit(dev)
for x in test:
    print(f"  {x.name:21} predicted {predict(x, f, o):5.1f} published {x.X:3.0f}: "
          f"{error(x, f, o):+6.1%}")
errors = [abs(error(x, f, o)) for x in test]
print(f"median {median(errors):.1%}, worst {max(errors):.1%}")
print(accept(dev, test, f, o))
