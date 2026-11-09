import numpy as np
from s08_evidence import rbf
from s10_record import fit, forecast, record, report
from s11_composite import season


def quadratic(a, b, scale, length):
    """The kernel of a quadratic in (year - 1985) with Gaussian coefficients: a trend that may accelerate."""
    return scale**2 * (1 + np.multiply.outer(a - 1985, b - 1985) / length**2) ** 2


def composite(a, b, s1, l1, s2, smooth, decay, s3, l3):
    return quadratic(a, b, s1, l1) + season(a, b, s2, smooth, decay) + rbf(a, b, l3, s3)


if __name__ == "__main__":
    t, y = record()
    train = t < 2010
    level = y[train].mean()
    params, ev = fit(composite, t[train], y[train] - level, start=(30.0, 20.0, 3.0, 1.0, 50.0, 0.5, 1.0, 0.2))
    print("trend: scale {:.1f}, length {:.1f} years; season: scale {:.2f}, smoothness {:.2f}, decay {:.0f} years;"
          .format(*params[:5]))
    print("wiggles: scale {:.2f}, length {:.2f} years; noise {:.2f}; log evidence ".format(*params[5:]) + f"{ev:.1f}")
    mean, sd = forecast(composite, params, t[train], y[train] - level, t[~train])
    report("quadratic trend", mean + level, sd, y[~train])
    print(f"forecast for 2019: {mean[-12:].mean() + level:.1f}; actual {y[-12:].mean():.1f}")
