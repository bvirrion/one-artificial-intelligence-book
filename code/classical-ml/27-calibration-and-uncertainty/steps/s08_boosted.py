import xgboost as xgb
from s04_temperature import ece, splits
from sklearn.metrics import roc_auc_score


def report(name, p_good, y):
    """AUC, and the calibration of p(good) itself: in each bin of p(good), the share of rows that are good."""
    print(f"{name:22s}: AUC {roc_auc_score(y, p_good):.4f}, mean p(good) {p_good.mean():.3f}"
          f" (share good {y.mean():.3f}), its calibration error {ece(p_good, y == 1):.3f}")


if __name__ == "__main__":
    (Xa, ya), _, (Xt, yt) = splits()
    for w in (1.0, 4.0):
        model = xgb.XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.1, scale_pos_weight=w,
                                  n_jobs=1, random_state=0).fit(Xa, ya)
        p = model.predict_proba(Xt)[:, 1]
        report(f"good rows weighted {w:.0f}x", p, yt)
    report("odds divided back by 4", p / (p + 4.0 * (1 - p)), yt)
