"""Weekend problem: four detectors on four planted shifts and on no shift, with the day each first fires."""
import numpy as np
import shift as S
from lab.driftdetect import bbse, classifier_test, confusion, feature_tests, psi
from lab.evalstats import holm
from sklearn.metrics import roc_auc_score

AGES = {"account_age_days", "card_age_days"}  # they grow with the calendar in every world (exercise 2)
C = confusion(S.p_ref >= S.threshold, S.y[S.ref])
block_ref = C[1].sum()
se = np.sqrt(block_ref * (1 - block_ref) / 7 / 700)  # a week of about 700 orders a day
CASES = {"none": {}, "covariate": S.SCENARIOS["covariate"], "harmless": {"harmless": (240, 1.0)},
         "label": S.SCENARIOS["label"], "concept": S.SCENARIOS["concept"]}
ref_rows = S.o.day.between(150, 179).to_numpy()
auc_ref = roc_auc_score(S.base.labels_known_at(210).to_numpy()[ref_rows], S.model.predict_proba(S.X[ref_rows])[:, 1])
print(f"reference: block rate {block_ref:.4f}, fraud rate {C.sum(axis=0)[1]:.4f}, matured-label AUC {auc_ref:.3f}")
print("scenario   A inputs flagged (Holm, not ages); largest PSI   B classifier AUC   C block rate, BBSE rate"
      "   D matured AUC")
first = {}
for name, knobs in CASES.items():
    w = S.world(knobs)
    o, X = w.orders, S.features(w.orders)
    days, s = o.day.to_numpy(), S.scores(X)
    now = (days >= 240) & (days < 300)
    t = feature_tests(S.X[S.ref], X[now])
    moved = [f for f, r in zip(t.index, holm(t.p.to_numpy()), strict=True) if r and f not in AGES]
    psis = {f: psi(S.X[S.ref][f], X[now][f]) for f in X.columns}
    top = max(psis, key=psis.get)
    c2 = classifier_test(S.X[S.ref], X[now], n_perm=200)["auc"]
    est = bbse(C, s[now] >= S.threshold)["prior_cur"][1]
    late = (days >= 240) & (days < 270)
    auc_late = roc_auc_score(w.labels_known_at(300).to_numpy()[late], s[late])
    print(f"{name:9s}  {', '.join(moved) or '-':28s} {top} {psis[top]:.3f}   {c2:16.3f}   "
          f"{np.mean(s[now] >= S.threshold):.4f}, {est:.4f}   {auc_late:13.3f}")
    fire = {}
    for d in range(240, 300):  # A: one day of orders against the reference
        td = feature_tests(S.X[S.ref], X[days == d])
        if any(r and f not in AGES for f, r in zip(td.index, holm(td.p.to_numpy()), strict=True)):
            fire["A"] = d - 240
            break
    for d in range(246, 300):  # C: the block rate of the last seven days, three standard errors away
        b = np.mean(s[(days > d - 7) & (days <= d)] >= S.threshold)
        if abs(b - block_ref) > 3 * se:
            fire["C"] = d - 240
            break
    for check in range(250, 366, 5):  # D: orders 30-59 days old, AUC five points below the reference
        rows = (days >= check - 59) & (days <= check - 30)
        if roc_auc_score(w.labels_known_at(check).to_numpy()[rows], s[rows]) < auc_ref - 0.05:
            fire["D"] = check - 240
            break
    first[name] = fire
print("days after the shift began until each detector fires (- = not within the run)")
for name, fire in first.items():
    print(f"{name:9s}  A {fire.get('A', '-')!s:>3}   C {fire.get('C', '-')!s:>3}   D {fire.get('D', '-')!s:>3}")
