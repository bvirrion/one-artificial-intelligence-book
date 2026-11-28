"""The fit and the acceptance test, written before any prediction was compared.
fit: the f and o that minimise the root mean square of log(predicted / published) over the
points it is given, on a grid. accept: the model is accepted when no point it is judged on
helped to fit it, and every held-out point of the development paper's own table is within
15 %; points from other papers or parts are reported, median and worst, with no threshold."""
from math import log, sqrt
from statistics import median

from throughput import error

TOLERANCE = 0.15
GRID = [(f / 100, o / 10) for f in range(30, 81) for o in range(11)]


def fit(points, comm=True, v=1):
    def rms(fo):
        return sqrt(sum(log(1 + error(x, *fo, comm, v)) ** 2 for x in points) / len(points))
    return min(GRID, key=rms)


def accept(fitted_on, judged, f, o, comm=True):
    if {x.name for x in fitted_on} & {x.name for x in judged}:
        return "REFUSED: fitted on points it is judged on"
    same = [abs(error(x, f, o, comm)) for x in judged if x.paper == "F1"]
    other = [abs(error(x, f, o, comm)) for x in judged if x.paper != "F1"]
    verdict = "ACCEPTED" if max(same) <= TOLERANCE else "REJECTED"
    return (f"{verdict}: same table worst {max(same):.1%}; other papers median "
            f"{median(other):.1%}, worst {max(other):.1%}")
