"""Exercise 5: each fold in time, its share of yes, and the model's mean prediction for it."""
import common  # noqa: F401
from s01_table import campaign
from s04_pipeline import pipeline
from s06_sentinel import COLUMNS, with_flag
from sklearn.model_selection import TimeSeriesSplit


def main():
    table = with_flag(campaign())
    without = [c for c in COLUMNS if c not in ("rate", "confidence")]
    rows = []
    for train, test in TimeSeriesSplit(5).split(table):
        model = pipeline(without).fit(table.iloc[train][without], table.iloc[train]["y"])
        part = table.iloc[test]
        rows.append((int(test[0]), float(part["y"].mean()), float(model.predict_proba(part[without])[:, 1].mean())))
    return rows


if __name__ == "__main__":
    for start, share, predicted in main():
        print(f"fold from row {start:5d}: share of yes {share:.3f}, mean predicted {predicted:.3f}")
