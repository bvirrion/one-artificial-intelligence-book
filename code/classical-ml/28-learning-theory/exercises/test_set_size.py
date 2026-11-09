"""Exercise 2: Hoeffding for one fixed model's test error."""
import numpy as np


def rows_for(eps=0.02, delta=0.05):
    return int(np.ceil(np.log(2 / delta) / (2 * eps**2)))


def margin(m=1000, delta=0.05):
    return float(np.sqrt(np.log(2 / delta) / (2 * m)))


def margin_reused(m=1000, delta=0.05, models=50):
    return float(np.sqrt(np.log(2 * models / delta) / (2 * m)))


if __name__ == "__main__":
    print(rows_for(), round(margin(), 4), round(margin_reused(), 4))
