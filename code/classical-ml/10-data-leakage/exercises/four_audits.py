"""Weekend problem: four anonymised reports, generated with one planted leak each. The scorecard."""
import common  # noqa: F401
import numpy as np
from s13_audit import flags, leak_audit
from sklearn.ensemble import HistGradientBoostingClassifier as Boost
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline


def fit_score(X, y, train, test):
    model = Boost(max_iter=60, random_state=0).fit(X[train], y[train])
    return roc_auc_score(y[test], model.predict_proba(X[test])[:, 1])


def split(n):
    order = np.random.default_rng(1).permutation(n)
    return order[: 3 * n // 4], order[3 * n // 4 :]


def audit_a(rows=6000):
    """Churn. One column is the refund paid when a customer leaves."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(rows, 5))
    y = (rng.random(rows) < 1 / (1 + np.exp(1.5 - X[:, 0]))).astype(int)
    refund = y * rng.lognormal(3, 1, rows) * (rng.random(rows) < 0.8)
    train, test = split(rows)
    return np.c_[X, refund], X, y, train, test, train, test, None


def audit_b(days=4000):
    """Daily demand: above or below normal? One column is a centred seven-day average, today's neighbours included."""
    rng = np.random.default_rng(11)
    level = np.zeros(days)
    for i in range(1, days):
        level[i] = 0.8 * level[i - 1] + rng.normal()
    week = np.arange(days) % 7
    y = (level + np.sin(2 * np.pi * week / 7) > 0).astype(int)
    today = np.c_[week, rng.normal(size=days)]
    centred = np.convolve(y, np.ones(7) / 7, mode="same")
    train, test = split(days)
    later = np.arange(3 * days // 4), np.arange(3 * days // 4, days)
    return np.c_[today, centred], today, y, train, test, *later, None


def audit_c(patients=60, visits=8):
    """A clinic: many visits per patient, and the label belongs to the patient. No column has any signal."""
    rng = np.random.default_rng(12)
    who = np.repeat(np.arange(patients), visits)
    fingerprint = rng.normal(size=(patients, 6))
    y = rng.integers(0, 2, patients)[who]
    X = fingerprint[who] + 0.3 * rng.normal(size=(len(who), 6))
    train, test = split(len(who))
    return X, X, y, train, test, train, test, who


def audit_d(rows=120, columns=3000):
    """Lab assays: thousands of columns, the best 30 chosen before the report's cross-validation. All noise."""
    rng = np.random.default_rng(13)
    X, y = rng.normal(size=(rows, columns)), rng.integers(0, 2, rows)
    return X, y


def scorecard():
    rows = []
    for name, build in (("A churn, target", audit_a), ("B demand, temporal", audit_b)):
        leaky, honest, y, train, test, fit, held, _ = build()
        run = lambda a, b, tr=train, te=test: fit_score(a, b, tr, te)  # noqa: E731
        report = leak_audit(run, leaky, y, train, test)
        rows.append((name, run(leaky, y), fit_score(honest, y, fit, held), report))
    leaky, _, y, train, test, _, _, who = audit_c()
    forest = Boost(max_iter=60, random_state=0)
    plain = cross_val_score(forest, leaky, y, cv=KFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
    grouped = cross_val_score(forest, leaky, y, cv=GroupKFold(5), groups=who, scoring="roc_auc").mean()
    run = lambda a, b: fit_score(a, b, train, test)  # noqa: E731
    rows.append(("C clinic, group", plain, grouped, leak_audit(run, leaky, y, train, test, groups=who)))
    X, y = audit_d()
    first = cross_val_score(LogisticRegression(), SelectKBest(f_classif, k=30).fit_transform(X, y), y, cv=5,
                            scoring="roc_auc").mean()
    pipeline = make_pipeline(SelectKBest(f_classif, k=30), LogisticRegression())
    inside = cross_val_score(pipeline, X, y, cv=5, scoring="roc_auc").mean()
    def run_d(a, b):
        chosen = SelectKBest(f_classif, k=30).fit_transform(a, b)
        return cross_val_score(LogisticRegression(), chosen, b, cv=5, scoring="roc_auc").mean()
    train, test = split(len(y))
    rows.append(("D assays, preprocessing", first, inside, leak_audit(run_d, X, y, train, test)))
    return [(n, float(a), float(b), r) for n, a, b, r in rows]


if __name__ == "__main__":
    print("report                  reported honest  gap  best column  adv.  flags")
    for name, reported, honest, report in scorecard():
        print(f"{name:24s} {reported:6.3f} {honest:6.3f} {100 * (reported - honest):5.1f} {report['alone']:12.3f} "
              f"{report['adversarial']:5.3f}  {' '.join(flags(report))}")
    leaky, _, y, train, test, *_ = audit_a()
    print(f"A, refund alone AUC {fit_score(leaky[:, [5]], y, train, test):.3f}")
    leaky, _, y, train, test, *_ = audit_b()
    print(f"B, centred average alone AUC {fit_score(leaky[:, [2]], y, train, test):.3f}")
    scatter = []
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        who = np.repeat(np.arange(60), 8)
        X = rng.normal(size=(60, 6))[who] + 0.3 * rng.normal(size=(480, 6))
        y = rng.integers(0, 2, 60)[who]
        scatter.append(cross_val_score(Boost(max_iter=60, random_state=0), X, y, cv=GroupKFold(5), groups=who,
                                       scoring="roc_auc").mean())
    print(f"clinic, ten more tables, patient folds: mean {np.mean(scatter):.3f}  spread {np.std(scatter):.3f}")
