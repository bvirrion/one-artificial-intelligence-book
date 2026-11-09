import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score


def rentals(seed=0, hours=17520):
    """A generated log of bike rentals, one row per hour for two years. Nothing here is real."""
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    hour, day = t % 24, t // 24
    weekday = day % 7
    temp = 15 + 10 * np.sin(2 * np.pi * day / 365) + rng.normal(0, 3, 731)[day]
    mood = np.zeros(hours)  # the weather we did not record: it lasts for hours
    for i in range(1, hours):
        mood[i] = 0.9 * mood[i - 1] + rng.normal(0, 0.15)
    commute = np.exp(-((hour - 8) ** 2) / 4) + np.exp(-((hour - 18) ** 2) / 6)
    leisure = np.exp(-((hour - 14) ** 2) / 16) * (weekday >= 5)
    scale = (1 + 0.6 * t / hours) * np.exp(mood) * np.clip(temp / 15, 0.2, 2)
    registered = rng.poisson((15 + 150 * commute * (weekday < 5) + 40 * leisure) * scale)
    casual = rng.poisson((3 + 60 * leisure) * scale)
    frame = pd.DataFrame({"hour": hour, "weekday": weekday, "temp": temp, "year": t // 8760})
    frame["casual"], frame["registered"] = casual, registered
    frame["count"] = casual + registered
    return frame


def r2(frame, features, train, test):
    model = HistGradientBoostingRegressor(random_state=0)
    model.fit(frame.loc[train, features], frame.loc[train, "count"])
    return r2_score(frame.loc[test, "count"], model.predict(frame.loc[test, features]))


def random_split(n, seed=0):
    order = np.random.default_rng(seed).permutation(n)
    return order[: 3 * n // 4], order[3 * n // 4 :]


HONEST = ["hour", "weekday", "temp", "year"]

if __name__ == "__main__":
    frame = rentals()
    train, test = random_split(len(frame))
    print("rows", len(frame), " mean count", round(frame["count"].mean(), 1))
    print(f"R^2 with honest features, random split {r2(frame, HONEST, train, test):.3f}")
