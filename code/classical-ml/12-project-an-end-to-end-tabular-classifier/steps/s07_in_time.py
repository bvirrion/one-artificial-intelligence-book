import numpy as np
from s01_table import campaign
from s04_pipeline import pipeline
from s06_sentinel import COLUMNS, with_flag
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score


def scores(table, columns, folds):
    return cross_val_score(pipeline(columns), table[columns], table["y"], cv=folds, scoring="roc_auc")


if __name__ == "__main__":
    table = with_flag(campaign())
    plain = scores(table, COLUMNS, KFold(5, shuffle=True, random_state=0))
    in_time = scores(table, COLUMNS, TimeSeriesSplit(5))
    print("random folds  ", np.round(plain, 3), f"mean {plain.mean():.3f}")
    print("folds in time ", np.round(in_time, 3), f"mean {in_time.mean():.3f}")
