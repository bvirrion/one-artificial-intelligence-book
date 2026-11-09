import numpy as np
from s01_table import campaign
from s03_contract import KNOWN_BEFORE_THE_CALL
from s04_pipeline import auc, pipeline


def with_flag(table):
    """Replace the sentinel by what it means: a flag, and the days only when they exist."""
    out = table.copy()
    out["contacted"] = (table["pdays"] != 999).astype(int)
    out["recent"] = np.where(table["pdays"] != 999, 30 - table["pdays"], 0)
    return out.drop(columns="pdays")


COLUMNS = [c for c in KNOWN_BEFORE_THE_CALL if c != "pdays"] + ["contacted", "recent"]

if __name__ == "__main__":
    table = campaign()
    real = table.loc[table["pdays"] != 999, "pdays"]
    print(f"pdays: mean {table['pdays'].mean():.0f} days, of real values only {real.mean():.0f}")
    fit = table.sample(frac=0.75, random_state=0)
    score = table.drop(fit.index)
    plain = pipeline(KNOWN_BEFORE_THE_CALL).fit(fit[KNOWN_BEFORE_THE_CALL], fit["y"])
    print(f"999 as a number AUC {auc(plain, score, KNOWN_BEFORE_THE_CALL):.3f}")
    a, b = with_flag(fit), with_flag(score)
    flagged = pipeline(COLUMNS).fit(a[COLUMNS], a["y"])
    print(f"flag and days   AUC {auc(flagged, b, COLUMNS):.3f}")
    recent = table[table["pdays"] != 999]
    print(f"among contacted rows: 999-model AUC {auc(plain, recent, KNOWN_BEFORE_THE_CALL):.3f},", end=" ")
    print(f"flag-model AUC {auc(flagged, with_flag(recent), COLUMNS):.3f}")
