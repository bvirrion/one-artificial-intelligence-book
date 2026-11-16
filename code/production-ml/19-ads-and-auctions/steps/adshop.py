"""Chapter 19's sponsored listings: thirty advertisers who sell in the shop's
categories, the impressions of their ads with a click or not, and the searches whose
auctions place them.

advertisers() -> Advertisers; impressions(n, seed, drift) -> DataFrame;
auctions(n, seed) -> (contexts, candidates, listings, values): the searches to fill;
true_ctr(...) -> the true click-through rates the outcomes are measured with.
"""
from typing import NamedTuple

import numpy as np
import pandas as pd
from lab.recsim import CATEGORIES, examination

N_ADV, SLOTS, PLANTED = 30, 3, 18  # PLANTED: the big advertiser whose clicks fall
DEVICES = ("app", "desktop", "mobile")
BASE, MATCH = -3.3, 1.0  # attraction: sigmoid(BASE + appeal + MATCH * same category)
DEVICE_EFFECT = np.array([0.3, 0.0, -0.2])
LISTINGS = 50  # listings per advertiser, a few popular and many rarely shown
POPULARITY = np.arange(1, LISTINGS + 1) ** -1.1
POPULARITY /= POPULARITY.sum()


class Advertisers(NamedTuple):
    category: np.ndarray  # index into CATEGORIES, three advertisers per category
    appeal: np.ndarray  # how attractive the advertiser's listings are
    value: np.ndarray  # what a click is worth to the advertiser, in dollars
    size: np.ndarray  # its share of the impressions it competes for
    listing: np.ndarray  # (advertiser, listing): the listing's own extra appeal


def advertisers(seed: int = 0) -> Advertisers:
    rng = np.random.default_rng([seed, 19])
    size = rng.pareto(1.2, N_ADV) + 0.05  # a few big advertisers, many small ones
    return Advertisers(np.arange(N_ADV) % len(CATEGORIES), rng.normal(0, 0.5, N_ADV),
                       np.round(rng.lognormal(0, 0.5, N_ADV), 2), size / size.sum(),
                       rng.normal(0, 0.3, (N_ADV, LISTINGS)))


def attraction(ads, adv, listing, query, device, hour, drift=0.0):
    """The chance of a click on the top slot: sigmoid of the advertiser's and the
    listing's appeal, a bonus when the advertiser sells in the query's category, the
    device and the hour. With `drift`, the planted advertiser's clicks fall by a factor
    1 + drift."""
    x = (BASE + ads.appeal[adv] + ads.listing[adv, listing]
         + MATCH * (ads.category[adv] == query)
         + DEVICE_EFFECT[device] + 0.3 * np.sin(2 * np.pi * hour / 24))
    p = 1 / (1 + np.exp(-x))
    return np.where(adv == PLANTED, p / (1 + drift), p)


def _draw(ads, query, rng, same=0.8):
    """An advertiser for each query: of the query's category with chance `same`, else
    any; within either, in proportion to size."""
    n, out = len(query), np.empty(len(query), dtype=int)
    pick_same = rng.random(n) < same
    for c in range(len(CATEGORIES)):
        rows = np.flatnonzero((query == c) & pick_same)
        own = np.flatnonzero(ads.category == c)
        out[rows] = rng.choice(own, len(rows), p=ads.size[own] / ads.size[own].sum())
    rows = np.flatnonzero(~pick_same)
    out[rows] = rng.choice(N_ADV, len(rows), p=ads.size)
    return out


def impressions(n: int, seed: int, drift: float = 0.0) -> pd.DataFrame:
    """n impressions of a sponsored listing, each at a random slot, with the click."""
    ads, rng = advertisers(), np.random.default_rng([seed, 191])
    query = rng.integers(0, len(CATEGORIES), n)
    device = rng.choice(len(DEVICES), n, p=[0.3, 0.3, 0.4])
    hour = rng.integers(0, 24, n)
    adv = _draw(ads, query, rng)
    listing = rng.choice(LISTINGS, n, p=POPULARITY)
    pos = rng.integers(0, SLOTS, n)
    p = examination(pos) * attraction(ads, adv, listing, query, device, hour, drift)
    return pd.DataFrame({"query": np.array(CATEGORIES)[query], "device":
                         np.array(DEVICES)[device], "hour": hour, "adv": adv,
                         "listing": adv * LISTINGS + listing, "pos": pos, "p": p,
                         "click": (rng.random(n) < p).astype(int)})


def auctions(n: int, seed: int, rivals: int = 3):
    """n searches to fill: each a context (query, device, hour), six candidate
    advertisers (the three of the query's category and `rivals` others by size), the
    listing each would show, and what a click is worth to each for this search, around
    its usual value."""
    ads, rng = advertisers(), np.random.default_rng([seed, 192])
    query = rng.integers(0, len(CATEGORIES), n)
    context = pd.DataFrame({"query": np.array(CATEGORIES)[query], "device": np.array(
        DEVICES)[rng.choice(3, n, p=[0.3, 0.3, 0.4])], "hour": rng.integers(0, 24, n)})
    own = np.stack([np.flatnonzero(ads.category == c) for c in query])
    other = np.empty((n, rivals), dtype=int)
    for r in range(n):
        p = np.where(ads.category == query[r], 0, ads.size)
        other[r] = rng.choice(N_ADV, rivals, replace=False, p=p / p.sum())
    cand = np.concatenate([own, other], axis=1)
    listing = cand * LISTINGS + rng.choice(LISTINGS, cand.shape, p=POPULARITY)
    value = np.round(ads.value[cand] * rng.lognormal(0, 0.3, cand.shape), 2)
    return context, cand, listing, value


def true_ctr(context, cand, listing, drift=0.0):
    """The simulator's true chance of a click on the top slot, per search and
    candidate: what the auctions' outcomes are measured with."""
    ads = advertisers()
    query = pd.Index(CATEGORIES).get_indexer(context["query"])[:, None]
    device = pd.Index(DEVICES).get_indexer(context.device)[:, None]
    hour = context.hour.to_numpy()[:, None]
    return attraction(ads, cand, listing % LISTINGS, query, device, hour, drift)
