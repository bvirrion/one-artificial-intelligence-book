"""Exercise 8: a concept shift of growing strength, seen by each detector."""
import shift as S
from lab.driftdetect import bbse, classifier_test, confusion
from sklearn.metrics import roc_auc_score

C = confusion(S.p_ref >= S.threshold, S.y[S.ref])
print("strength   AUC   cost per 1,000  true rate  BBSE   error   classifier AUC")
for s in (0.0, 0.25, 0.5, 0.75, 1.0):
    Xs, ys, am = S.after({"concept": (240, s)} if s else {})
    p = S.scores(Xs)
    est = bbse(C, p >= S.threshold)["prior_cur"][1]
    c2 = classifier_test(S.X[S.ref], Xs, n_perm=100)["auc"]
    print(f"{s:8.2f}  {roc_auc_score(ys, p):.3f}  {S.cost(p >= S.threshold, ys, am):14,.0f}  {ys.mean():9.4f}  "
          f"{est:.4f}  {est / ys.mean() - 1:+6.1%}  {c2:14.3f}")
