"""The leak: f and o fitted on the test set itself. Its error on the test set is lower, by
construction; on the development points, now playing new configurations, it is not; and the
acceptance test refuses it before looking at any error."""
from math import log, sqrt

from acceptance import accept, fit
from points import dev, test
from throughput import error


def rms(points, f, o):
    return sqrt(sum(log(1 + error(x, f, o)) ** 2 for x in points) / len(points))


for name, fo in (("development", fit(dev)), ("test", fit(test))):
    print(f"fitted on the {name} set: f = {fo[0]:.2f}")
    print(f"  rms log error: test set {rms(test, *fo):.3f}, "
          f"development set {rms(dev, *fo):.3f}")
    print(f"  1.7B {error(dev[0], *fo):+.1%}, 530B {error(dev[-1], *fo):+.1%}")
print(accept(test, test, *fit(test)))
