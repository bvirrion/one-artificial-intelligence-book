"""Exercise 2: what a linear model does with 999: the slope of pdays, and its prediction for a recent call."""
import common  # noqa: F401
import numpy as np
from s01_table import campaign
from s03_contract import KNOWN_BEFORE_THE_CALL
from s04_pipeline import pipeline


def main():
    table = campaign()
    model = pipeline(KNOWN_BEFORE_THE_CALL).fit(table[KNOWN_BEFORE_THE_CALL], table["y"])
    names = model[0].get_feature_names_out()
    slope = float(model[-1].coef_[0][list(names).index("numbers__pdays")])
    probe = table[KNOWN_BEFORE_THE_CALL].iloc[:2000].copy()
    rates = []
    for days in (1, 29, 999):
        probe["pdays"] = days
        rates.append(float(model.predict_proba(probe)[:, 1].mean()))
    contacted = table["pdays"] != 999
    truth = (float(table.loc[contacted & (table["pdays"] <= 5), "y"].mean()),
             float(table.loc[contacted & (table["pdays"] >= 25), "y"].mean()), float(table.loc[~contacted, "y"].mean()))
    return slope, rates, truth


if __name__ == "__main__":
    slope, rates, truth = main()
    print(f"slope of standardised pdays {slope:.3f}")
    print("mean predicted at pdays = 1, 29, 999:", np.round(rates, 3))
    print("actual share of yes, recent (<= 5), old (>= 25), never:", np.round(truth, 3))
