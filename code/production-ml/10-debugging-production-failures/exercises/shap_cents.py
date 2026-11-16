"""Exercise 7: SHAP attribution for tickets 1 and 3: the three inputs whose mean SHAP
value changed most between the normal window and the ticket's."""
import debugging as D
from lab.shopworld import inject


def mean_shap(model, X):
    c = model.predict_proba(X, pred_contrib=True)[:, :-1].mean(axis=0)
    return dict(zip(X.columns, c, strict=True))


o, model, t = D.deploy()
oc = inject(o, "cents", 300)
o3, model3, _ = D.deploy(D.CONCEPT)
cases = {"ticket 1, amounts in cents": (model, o[D.days(o, 293, 299)], oc[D.days(oc, 300, 306)]),
         "ticket 3, all orders": (model3, o3[D.days(o3, 210, 239)], o3[D.days(o3, 240, 269)])}
known = (o3.chargeback == 1) & (o3.label_day < 300)
cases["ticket 3, matured frauds"] = (model3, o3[D.days(o3, 210, 239) & known],
                                     o3[D.days(o3, 240, 269) & known])
for name, (m, a, b) in cases.items():
    sa, sb = mean_shap(m, D.pipeline(a)), mean_shap(m, D.pipeline(b))
    top = sorted(sa, key=lambda c: -abs(sb[c] - sa[c]))[:3]
    print(f"{name}: " + ", ".join(f"{c} {sb[c] - sa[c]:+.3f}" for c in top))
