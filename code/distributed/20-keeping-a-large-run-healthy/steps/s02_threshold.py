"""Simulated: a threshold on the loss's rise above its recent level, set at the highest rise of one good hour, then
left to watch clean weeks."""
import numpy as np
from sim import clean, episodes, window_mean


def rise(run):
    return run["loss"] - window_mean(run["loss"], 600, 100)  # the loss now, against its mean a little while ago


if __name__ == "__main__":
    level = np.nanmax(rise(clean(0))[10_000:10_360])  # one good hour: 360 steps of 10 s
    print(f"threshold from one good hour: a rise of {level:.3f}")
    for seed in range(1, 6):
        alerts = episodes(rise(clean(seed)) > level)
        print(f"clean week {seed}: {len(alerts)} alerts, {len(alerts) / 7:.0f} a day")
