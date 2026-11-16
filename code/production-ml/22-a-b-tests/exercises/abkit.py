"""Shared by the chapter 22 exercises: the traffic, both outcomes of every user, and
the daily looks of the steps. Because `expsim.run` draws the same random numbers
whatever the arms, a user's outcome under any assignment is their outcome with
everyone in control or everyone treated, picked by their own arm."""
import numpy as np
import scipy.sparse as sp
from lab import expsim
from scipy import stats

traffic = expsim.make_traffic(seed=0)
N, DAYS = traffic.n, traffic.days
PEOPLE = ~traffic.bot


def outcomes(effect, days=None):
    """Per-user outcomes with everyone in control and with everyone treated."""
    return (expsim.per_user(expsim.run(traffic), N, days=days),
            expsim.per_user(expsim.run(traffic, np.ones(N, int), effect), N, days=days))


def pick(both, arm, key):
    control, treated = both
    a = np.asarray(arm).reshape(-1, *([1] * (control[key].ndim - 1)))
    return np.where(a == 1, treated[key], control[key])


def salts(prefix, k):
    return [expsim.assign(traffic.user, f"{prefix}-{j}") for j in range(k)]


def looks(arm, metric):
    """As in the steps: the daily difference in mean `metric` over the users arrived
    by each day, its standard error, the users an arm and the pair variance."""
    group = sp.csr_matrix((np.ones(N), (arm * DAYS + traffic.arrival, np.arange(N))),
                          shape=(2 * DAYS, N))
    d = np.arange(DAYS)
    n = np.cumsum(np.asarray(group.sum(axis=1)).reshape(2, DAYS), axis=1)
    s1, s2 = (np.cumsum((group @ y).reshape(2, DAYS, DAYS), axis=1)[:, d, d]
              for y in (metric, metric**2))
    mean, var = s1 / n, (s2 - s1**2 / n) / (n - 1)
    return (mean[1] - mean[0], np.sqrt(var[0] / n[0] + var[1] / n[1]),
            np.minimum(n[0], n[1]), var[0] + var[1])


def p_naive(diff, se, *_):
    return 2 * stats.norm.sf(np.abs(diff) / se)


def p_sequential(diff, se, n, v, tau=0.01):
    return np.minimum.accumulate(expsim.always_valid_p(diff, n, v, tau))
