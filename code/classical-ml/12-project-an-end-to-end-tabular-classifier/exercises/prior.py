"""Exercise 6: correct the odds for the new base rate, then choose the threshold by the cost formula alone."""
import common  # noqa: F401
import numpy as np
from s09_models import FINAL
from s10_threshold import COST, GAIN, fitted, profit_per_thousand


def corrected(p, old, new):
    odds = p / (1 - p) * (new / (1 - new)) / (old / (1 - old))
    return odds / (1 + odds)


def main():
    model, choose, last = fitted()
    old = 0.07  # the share of yes in the rows the model was fitted on, rounded: see the output of s01
    rows = []
    for name, part in (("validation", choose), ("test", last)):
        y, p = part["y"].to_numpy(), model.predict_proba(part[FINAL])[:, 1]
        new = float(y.mean())  # assumes the new rate is known; in practice it is estimated
        q = corrected(p, old, new)
        rows.append((name, new, float(p.mean()), float(q.mean()), profit_per_thousand(y, q, COST / GAIN),
                     profit_per_thousand(y, q, 0.0)))
    return rows


if __name__ == "__main__":
    for name, new, raw, fixed, profit, everyone in main():
        print(f"{name:10s} share {new:.3f}  mean predicted {raw:.3f} -> {fixed:.3f}  "
              f"profit at 1/8 {profit:.0f}  calling everyone {everyone:.0f}")
    assert np.isfinite(main()[0][4])
