import numpy as np
from s01_table import campaign
from s04_pipeline import pipeline
from s06_sentinel import with_flag
from s09_models import FINAL, split

COST, GAIN = 5.0, 40.0  # invented figures: a call costs 5, and a yes earns 40


def profit_per_thousand(y, score, threshold):
    call = score >= threshold
    if not call.any():
        return 0.0
    return 1000 * float(np.sum(GAIN * y[call] - COST)) / len(y)


def fitted():
    fit, choose, last = split(with_flag(campaign()))
    model = pipeline(FINAL).fit(fit[FINAL], fit["y"])
    return model, choose, last


GRID = np.round(np.arange(0.01, 0.41, 0.01), 2)

if __name__ == "__main__":
    model, choose, _ = fitted()
    y, score = choose["y"].to_numpy(), model.predict_proba(choose[FINAL])[:, 1]
    profits = [profit_per_thousand(y, score, t) for t in GRID]
    best = GRID[int(np.argmax(profits))]
    print(f"share of yes in the validation rows {y.mean():.3f}")
    print(f"best threshold on validation {best:.2f}, profit per 1000 rows {max(profits):.0f}")
    print(f"the cost formula 5/40 = {COST / GAIN:.3f}, profit {profit_per_thousand(y, score, COST / GAIN):.0f}")
    print(f"calling everyone: profit {profit_per_thousand(y, score, 0.0):.0f}")
