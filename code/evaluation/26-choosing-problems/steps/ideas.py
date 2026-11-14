"""A model of research, simulated: a stream of ideas, each good with a prior chance and
costing some days to run to completion; a researcher who works through them one at a time,
with or without a cheap test first; and the results finished in each year. A model, with
invented numbers, not data about any researcher."""
from dataclasses import dataclass

import numpy as np

YEAR = 250  # working days


@dataclass(frozen=True)
class Test:
    cost: float  # days
    sensitivity: float  # chance a good idea passes
    specificity: float  # chance a bad idea fails


@dataclass(frozen=True)
class Idea:
    prior: float = 0.1  # chance an idea is good
    days: tuple = (20, 40)  # a full project's cost, uniform
    value: float = 1.0  # what a good idea's result is worth


def career(idea: Idea, test: Test | None = None, years: int = 2000, seed: int = 0,
           other: tuple | None = None) -> np.ndarray:
    """The value finished in each of `years` years by one researcher who never stops.
    With a test, an idea that fails it is dropped after the test's cost; with
    other = (share, Idea), that share of the ideas are of the other kind."""
    rng, day, done = np.random.default_rng(seed), 0.0, np.zeros(years)
    while day < years * YEAR:
        kind = other[1] if other is not None and rng.random() < other[0] else idea
        good, days = rng.random() < kind.prior, rng.uniform(*kind.days)
        if test is not None:
            day += test.cost
            if rng.random() >= (test.sensitivity if good else 1 - test.specificity):
                continue
        day += days
        if good and day < years * YEAR:
            done[int(day // YEAR)] += kind.value
    return done


def rate(idea: Idea, test: Test | None = None) -> float:
    """Results per year by formula: value per idea over days per idea, times a year."""
    days = sum(idea.days) / 2
    if test is None:
        return YEAR * idea.prior * idea.value / days
    passed = idea.prior * test.sensitivity + (1 - idea.prior) * (1 - test.specificity)
    return YEAR * idea.prior * test.sensitivity * idea.value / (test.cost + passed * days)
