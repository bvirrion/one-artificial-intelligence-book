"""Exercise 6: the table of s10 with a logistic regression, where a mean-imputed spike is invisible."""
import numpy as np
from s10_informative_missing import table
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def main():
    Xa, ya = table(3000, 0)
    Xb, yb = table(3000, 1)
    mean = np.nanmean(Xa[:, 0])
    out = {}
    for name, flag in (("mean imputed", False), ("plus a missing flag", True)):
        A, B = np.nan_to_num(Xa, nan=mean), np.nan_to_num(Xb, nan=mean)
        if flag:
            A, B = np.c_[A, np.isnan(Xa[:, 0])], np.c_[B, np.isnan(Xb[:, 0])]
        model = LogisticRegression().fit(A, ya)
        out[name] = float(log_loss(yb, model.predict_proba(B)[:, 1]))
    return out


if __name__ == "__main__":
    print(main())
