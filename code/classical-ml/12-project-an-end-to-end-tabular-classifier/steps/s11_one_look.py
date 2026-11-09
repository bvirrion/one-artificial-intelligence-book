import tempfile
from pathlib import Path

import numpy as np
from s09_models import FINAL
from s10_threshold import GRID, fitted, profit_per_thousand
from sklearn.metrics import roc_auc_score


def open_test_set(stamp, table, force=False):
    """Hand over the test rows once. A second look must be asked for by name."""
    if stamp.exists() and not force:
        raise SystemExit(f"refused: the test set was already opened, see {stamp.name}")
    stamp.write_text("opened\n", encoding="utf8")
    return table


def interval(values, level=0.95):
    return np.quantile(values, [(1 - level) / 2, (1 + level) / 2])


if __name__ == "__main__":
    model, choose, last = fitted()
    y_c, s_c = choose["y"].to_numpy(), model.predict_proba(choose[FINAL])[:, 1]
    best = GRID[int(np.argmax([profit_per_thousand(y_c, s_c, t) for t in GRID]))]
    with tempfile.TemporaryDirectory() as tmp:  # a temporary stamp, so that this book's checker can rerun the step
        stamp = Path(tmp) / "test_opened.txt"
        test = open_test_set(stamp, last)
        y, score = test["y"].to_numpy(), model.predict_proba(test[FINAL])[:, 1]
        rng = np.random.default_rng(0)
        aucs, profits = [], []
        for _ in range(500):
            pick = rng.integers(0, len(y), len(y))
            aucs.append(roc_auc_score(y[pick], score[pick]))
            profits.append(profit_per_thousand(y[pick], score[pick], best))
        print(f"threshold {best:.2f}, chosen before this look")
        print(f"test AUC {roc_auc_score(y, score):.3f}, 95% interval {interval(aucs).round(3)}")
        low, high = interval(profits)
        print(f"profit per 1000 rows {profit_per_thousand(y, score, best):.0f}, 95% interval [{low:.0f}, {high:.0f}]")
        print(f"calling everyone in these rows: profit {profit_per_thousand(y, score, 0.0):.0f}")
        print(f"share of yes in these rows {y.mean():.3f}")
        try:
            open_test_set(stamp, last)
        except SystemExit as e:
            print(e)
