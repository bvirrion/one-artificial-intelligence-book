import numpy as np


def rolling_mean_feature(values, window):
    """For each day t, the mean of the last `window` values, to predict values[t]."""
    out = np.full(len(values), np.nan)
    for t in range(window - 1, len(values)):
        out[t] = values[t - window + 1:t + 1].mean()
    return out
