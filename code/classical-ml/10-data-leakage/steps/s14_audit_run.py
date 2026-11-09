import numpy as np
from s01_rentals import HONEST, rentals
from s06_sensors import sensors
from s08_selected import noise, selected_first
from s09_pipeline import selected_inside
from s11_campaign import campaign
from s12_duplicates import with_copies
from s13_audit import flags, leak_audit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def fitted(X, y, train, test):
    model = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(X[train], y[train])
    return roc_auc_score(y[test], model.predict_proba(X[test])[:, 1])


def split(n, seed=1):
    order = np.random.default_rng(seed).permutation(n)
    return order[: 3 * n // 4], order[3 * n // 4 :]


def row(name, X, y, train, test, run=None, groups=None):
    run = run or (lambda a, b: fitted(a, b, train, test))
    score, report = run(X, y), leak_audit(run, X, y, train, test, groups)
    print(f"{name:24s} {score:.3f} {report['alone']:.3f} {report['permuted']:.3f} {report['adversarial']:.3f} "
          f"{report['group gap']:5.3f} {report['copies']:4d}  {' '.join(flags(report))}")


if __name__ == "__main__":
    print("pipeline                 AUC   alone perm. adv.  group copies flags")
    frame = rentals(hours=8760)
    frame["next_hour"] = frame["count"].shift(-1).fillna(0)
    busy = (frame["count"] > frame["count"].median()).to_numpy().astype(int)
    row("rentals, honest", frame[HONEST].to_numpy(), busy, *split(len(busy)))
    row("rentals, next hour", frame[HONEST + ["next_hour"]].to_numpy(), busy, *split(len(busy)))
    X, duration, y = campaign(rows=6000)
    row("campaign, honest", X, y, *split(len(y)))
    row("campaign, call length", np.c_[X, duration], y, *split(len(y)))
    X, y = with_copies(0.5)
    row("half the rows copied", X, y, *split(len(y)))
    X, y, batch = sensors()
    row("sensors, random split", X, y, *split(len(y)), groups=batch)
    row("sensors, batch split", X, y, np.flatnonzero(batch < 5), np.flatnonzero(batch >= 5))
    X, y = noise()
    train, test = split(len(y))
    row("noise, selected first", X, y, train, test, selected_first)
    row("noise, selected inside", X, y, train, test, selected_inside)
