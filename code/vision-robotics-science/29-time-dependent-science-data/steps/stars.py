"""Ch. 29's generated variable stars and their observing schedules.

    brightness(t, period, phase=0.0) -> magnitude offset: a sine and its first harmonic
    schedule(rng, nights=80) -> observation times in days: one reading on each of `nights`
        clear nights between days 60 and 300 (the star is behind the Sun otherwise), each
        near the same hour of the night
    observe(rng, period=3.7, nights=80, noise=0.03) -> (times, readings)
    lomb_scargle(t, y, freqs) -> normalised power at each frequency (cycles per day)
    peaks(freqs, power, n=3, apart=0.01) -> the n highest peaks, at least `apart` apart
"""
import numpy as np


def brightness(t, period, phase=0.0):
    angle = 2 * np.pi * t / period + phase
    return 0.3 * np.sin(angle) + 0.1 * np.sin(2 * angle + 0.8)


def schedule(rng, nights=80):
    days = np.arange(60, 300)
    clear = days[rng.random(len(days)) < 0.5]  # about 120 clear nights; 80 of them observed
    while len(clear) < nights:
        clear = days[rng.random(len(days)) < 0.5]
    chosen = np.sort(rng.choice(clear, nights, replace=False))
    return chosen + 0.1 + 0.04 * rng.standard_normal(nights)


def observe(rng, period=3.7, nights=80, noise=0.03, phase=0.0):
    t = schedule(rng, nights)
    return t, brightness(t, period, phase) + noise * rng.standard_normal(nights)


def lomb_scargle(t, y, freqs):
    """For each frequency, the share of the variance of y a sine fitted at that frequency
    explains, with the time shift tau that makes the sine and cosine terms independent."""
    y = y - y.mean()
    power = np.empty(len(freqs))
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        tau = np.arctan2(np.sin(2 * w * t).sum(), np.cos(2 * w * t).sum()) / (2 * w)
        c, s = np.cos(w * (t - tau)), np.sin(w * (t - tau))
        power[k] = (y @ c) ** 2 / (c @ c) + (y @ s) ** 2 / (s @ s)
    return power / (y @ y)


def peaks(freqs, power, n=3, apart=0.01):
    found = []
    for i in np.argsort(power)[::-1]:
        if all(abs(freqs[i] - freqs[j]) > apart for j in found):
            found.append(i)
        if len(found) == n:
            break
    return found
