import numpy as np


def make_rentals(seed=0, days=730):
    """A generated table of daily bicycle rentals. All of it is planted; no real city is behind it."""
    rng = np.random.default_rng(seed)
    day = np.arange(days)
    year = (day >= 365).astype(int)
    season = np.cos(2 * np.pi * (day - 200) / 365)
    temp = np.clip(0.5 + 0.28 * season + rng.normal(0, 0.08, days), 0, 1)
    feel = temp + rng.normal(0, 0.006, days)
    workday = (day % 7 < 5).astype(int)
    weather = rng.choice(3, days, p=[0.6, 0.3, 0.1])
    mean = 500 + 5000 * temp - 20000 * np.maximum(temp - 0.55, 0) ** 2 + 1800 * year
    mean = mean + 300 * workday - np.array([0, 500, 1900])[weather]
    count = mean + rng.normal(0, 150 + 0.12 * mean.clip(0))
    return {"temp": temp, "feel": feel, "year": year, "workday": workday, "weather": weather,
            "count": count.clip(0).round()}


if __name__ == "__main__":
    table = make_rentals()
    print("days", len(table["count"]), " columns", sorted(table))
    print("  temp  year  workday  weather  count")
    for i in range(0, 4):
        row = [table[k][i] for k in ("temp", "year", "workday", "weather", "count")]
        print(f"{row[0]:6.3f} {row[1]:5d} {row[2]:8d} {row[3]:8d} {row[4]:6.0f}")
