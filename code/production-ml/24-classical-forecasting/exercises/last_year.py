"""Exercise 5: same weekday last week against same weekday last year (364 days back),
plain and scaled by the growth of the last 28 days over the same 28 days a year before."""
import numpy as np
from fkit import ORIGINS, scaled_errors, y
from lab import forecasting


def last_year(x, h):
    return x[..., -364:-364 + h]


def last_year_grown(x, h):
    growth = x[..., -28:].sum(axis=-1) / x[..., -364 - 28:-364].sum(axis=-1)
    return last_year(x, h) * growth[..., None]


year_end = [i for i, o in enumerate(ORIGINS) if o >= 704]
for name, f in (("last week", forecasting.seasonal_naive), ("last year", last_year),
                ("last year, grown", last_year_grown)):
    e = scaled_errors(y, f)
    print(f"{name:17s} MASE {e.mean():.3f}; at the year-end origins {e[year_end].mean():.3f}"
          f", at the others {np.delete(e, year_end, axis=0).mean():.3f}")
