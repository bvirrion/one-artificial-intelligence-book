"""Weekend problem: the call-centre budget. Profit per thousand rows, with intervals, for four policies."""
import common  # noqa: F401
import numpy as np
from prior import corrected
from s01_table import campaign
from s04_pipeline import pipeline
from s06_sentinel import with_flag
from s09_models import FINAL, split
from s10_threshold import COST, GAIN, GRID, fitted, profit_per_thousand


def boot(y, score, threshold, n=500, seed=0):
    rng = np.random.default_rng(seed)
    picks = (rng.integers(0, len(y), len(y)) for _ in range(n))
    values = [profit_per_thousand(y[p], score[p], threshold) for p in picks]
    return np.quantile(values, [0.025, 0.975])


def main():
    model, choose, last = fitted()
    y_c, p_c = choose["y"].to_numpy(), model.predict_proba(choose[FINAL])[:, 1]
    best = GRID[int(np.argmax([profit_per_thousand(y_c, p_c, t) for t in GRID]))]
    y, p = last["y"].to_numpy(), model.predict_proba(last[FINAL])[:, 1]
    leaky_cols = FINAL + ["duration"]
    rows = {"chosen threshold": (profit_per_thousand(y, p, best), boot(y, p, best)),
            "calling everyone": (profit_per_thousand(y, p, 0.0), boot(y, p, 0.0)),
            "corrected odds, 1/8": (profit_per_thousand(y, corrected(p, 0.07, float(y_c.mean())), COST / GAIN),
                                    boot(y, corrected(p, 0.07, float(y_c.mean())), COST / GAIN))}
    a, b, c = split(with_flag(campaign()))
    leaky = pipeline(leaky_cols).fit(a[leaky_cols], a["y"])
    s_b = leaky.predict_proba(b[leaky_cols])[:, 1]
    promise_t = GRID[int(np.argmax([profit_per_thousand(b["y"].to_numpy(), s_b, t) for t in GRID]))]
    s_c = leaky.predict_proba(c[leaky_cols])[:, 1]
    rows["the leaky model's promise"] = (profit_per_thousand(c["y"].to_numpy(), s_c, promise_t),
                                         boot(c["y"].to_numpy(), s_c, promise_t))
    return best, rows


if __name__ == "__main__":
    best, rows = main()
    print(f"threshold chosen on validation {best:.2f}")
    for name, (value, (low, high)) in rows.items():
        print(f"{name:26s} {value:6.0f} per 1000 rows  [{low:.0f}, {high:.0f}]")
