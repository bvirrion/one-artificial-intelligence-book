"""A generated catalogue and its users, for Book 15's recommendation chapters (14-21).

Written in ch. 14. Every number is generated from a seed; the simulator alone knows each
user's taste, and so the true utility of any item to any user.

    make_recsim   a world: users with tastes that drift slowly, items in categories with
                  a power-law popularity, launch days, prices, return rates, series and
                  complements
    RecWorld.log        the organic log: views, each followed or not by a purchase
    RecWorld.show       a slate shown to users: examination by position, clicks,
                        purchases and returns
    RecWorld.sessions   short sessions with planted order: series, complements, repeats
    RecWorld.utility    the chance that a user buys an item once they look at it, the
                        quantity a recommender exists to raise
    examination         the chance that a user looks at position k of a slate

Views follow popularity as much as taste: a popular item is seen by many users who do
not much want it. That is what makes the popularity baseline hard to beat on a log and
easy to beat on utility, the gap ch. 14 measures.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORIES = ("books", "games", "garden", "home", "kitchen", "music", "outdoor", "sports", "tech", "toys")
BUY_A, BUY_B = -3.0, 1.5      # chance of a purchase after a look: sigmoid(BUY_A + BUY_B * affinity)
CLICK_A, CLICK_B = -1.0, 1.2  # chance of a click on an examined slot: sigmoid(CLICK_A + CLICK_B * affinity)
TASTE_WEIGHT = 2.5            # how much taste, against popularity, decides what a user views
ETA = 1.0                     # examination at 0-based position k: 1 / (k + 1) ** ETA
SECONDS = 86_400


def examination(k, eta: float = ETA):
    """The chance that a user looks at 0-based position k of a slate."""
    return 1.0 / (np.asarray(k, dtype=float) + 1.0) ** eta


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class RecWorld:
    seed: int
    days: int
    taste0: np.ndarray        # (users, dim) taste on day 0
    taste1: np.ndarray        # (users, dim) the direction it drifts to by the last day
    drift: float
    activity: np.ndarray      # (users,) expected views over the whole period
    item_vec: np.ndarray      # (items, dim)
    item_bias: np.ndarray     # (items,) log popularity
    category: np.ndarray      # (items,) index into CATEGORIES
    price: np.ndarray         # (items,) dollars
    launch: np.ndarray        # (items,) first day the item can be seen
    return_rate: np.ndarray   # (items,) chance a purchase comes back
    series_next: np.ndarray   # (items,) the next item of its series, or -1
    complement: np.ndarray    # (items,) an item often bought after it, or -1

    @property
    def n_users(self) -> int:
        return len(self.taste0)

    @property
    def n_items(self) -> int:
        return len(self.item_vec)

    def taste(self, users, day) -> np.ndarray:
        """Users' tastes on `day` (a scalar or one day per user)."""
        w = self.drift * np.clip(np.asarray(day, dtype=float), 0, self.days) / self.days
        w = np.asarray(w)[..., None] if np.ndim(w) else w
        return np.sqrt(1 - w ** 2) * self.taste0[users] + w * self.taste1[users]

    def affinity(self, users, items, day=None) -> np.ndarray:
        """Taste times item, users (n,) against items (n, k) or (k,); `day` defaults to the last."""
        t = self.taste(np.asarray(users), self.days if day is None else day)
        v = self.item_vec[np.asarray(items)]
        return np.einsum("nd,nkd->nk", t, v) if v.ndim == 3 else t @ v.T

    def utility(self, users, items, day=None) -> np.ndarray:
        """The chance that the user buys the item once they look at it."""
        return _sigmoid(BUY_A + BUY_B * self.affinity(users, items, day))

    def items(self) -> pd.DataFrame:
        """What a recommender may know of each item: no taste vector, no return rate."""
        return pd.DataFrame({"item": np.arange(self.n_items),
                             "category": pd.Categorical.from_codes(self.category, CATEGORIES),
                             "price": self.price, "launch_day": self.launch})

    def _pick(self, users, days, rng, chunk=4_000) -> np.ndarray:
        """One organic view per (user, day): softmax over launched items of popularity + taste."""
        out = np.empty(len(users), dtype=np.int64)
        for a in range(0, len(users), chunk):
            u, d = users[a:a + chunk], days[a:a + chunk]
            logit = self.item_bias + TASTE_WEIGHT * np.einsum("nd,id->ni", self.taste(u, d), self.item_vec)
            logit[self.launch[None, :] > d[:, None]] = -np.inf
            out[a:a + chunk] = np.argmax(logit + rng.gumbel(size=logit.shape), axis=1)
        return out

    def log(self, seed: int = 1, days=None) -> pd.DataFrame:
        """The organic log over days [0, days): user, item, day, ts, purchased."""
        days = self.days if days is None else days
        rng = np.random.default_rng([self.seed, seed, 1])
        n = rng.poisson(self.activity * days / self.days)
        user = np.repeat(np.arange(self.n_users), n)
        ts = np.sort(rng.integers(0, days * SECONDS, len(user)))
        user = user[rng.permutation(len(user))]  # each view an independent draw over the period
        day = ts // SECONDS
        item = self._pick(user, day, rng)
        bought = rng.random(len(user)) < self.utility(user, item[:, None], day)[:, 0]
        frame = pd.DataFrame({"user": user, "item": item, "day": day, "ts": ts, "purchased": bought.astype(int)})
        return frame.sort_values(["ts", "user"], kind="stable").reset_index(drop=True)

    def show(self, users, slates, day=None, seed: int = 2, eta: float = ETA) -> dict:
        """Slates (n, k) of items shown to users (n,): each slot examined with examination(k),
        clicked with sigmoid(CLICK_A + CLICK_B * affinity) if examined, bought with the
        utility if clicked, returned with the item's return rate if bought."""
        users, slates = np.asarray(users), np.asarray(slates)
        rng = np.random.default_rng([self.seed, seed, 2])
        aff = self._slate_affinity(users, slates, day)
        examined = rng.random(slates.shape) < examination(np.arange(slates.shape[1]), eta)
        click = examined & (rng.random(slates.shape) < _sigmoid(CLICK_A + CLICK_B * aff))
        buy = click & (rng.random(slates.shape) < _sigmoid(BUY_A + BUY_B * aff))
        back = buy & (rng.random(slates.shape) < self.return_rate[slates])
        return {"examined": examined, "click": click, "purchase": buy, "returned": back}

    def _slate_affinity(self, users, slates, day):
        t = self.taste(users, self.days if day is None else day)
        if np.ndim(t) == 1:
            t = np.broadcast_to(t, (len(users), t.shape[-1]))
        return np.einsum("nd,nkd->nk", t, self.item_vec[slates])

    def sessions(self, n: int, length: int = 12, seed: int = 3, p_series: float = 0.5,
                 p_complement: float = 0.35, p_repeat: float = 0.1) -> pd.DataFrame:
        """n sessions of `length` items by random users on random days. After an item the
        next is its series' next with p_series (when it has one), else its complement with
        p_complement (when it has one), else the same item again with p_repeat, else an
        organic view."""
        rng = np.random.default_rng([self.seed, seed, 3])
        user = rng.choice(self.n_users, n, p=self.activity / self.activity.sum())
        day = rng.integers(0, self.days, n)
        items = np.empty((n, length), dtype=np.int64)
        items[:, 0] = self._pick(user, day, rng)
        for s in range(1, length):
            prev, organic = items[:, s - 1], self._pick(user, day, rng)
            r = rng.random(n)
            nxt = np.where((self.series_next[prev] >= 0) & (r < p_series), self.series_next[prev], -1)
            r2 = rng.random(n)
            use_c = (nxt < 0) & (self.complement[prev] >= 0) & (r2 < p_complement)
            nxt = np.where(use_c, self.complement[prev], nxt)
            nxt = np.where((nxt < 0) & (rng.random(n) < p_repeat), prev, nxt)
            items[:, s] = np.where(nxt < 0, organic, nxt)
        return pd.DataFrame({"session": np.repeat(np.arange(n), length), "user": np.repeat(user, length),
                             "day": np.repeat(day, length), "step": np.tile(np.arange(length), n),
                             "item": items.ravel()})


def make_recsim(seed: int = 0, users: int = 5_000, items: int = 2_000, days: int = 120, dim: int = 8,
                alpha: float = 0.8, drift: float = 0.5, views: float = 20.0) -> RecWorld:
    """A world of `users` and `items`. Popularity follows a power law of exponent `alpha`
    over a random order of the items, independent of taste; tastes mix one or two favourite
    categories and drift by `drift` (0 none, 1 entirely) over `days`; users view `views`
    items on average, with a long tail of heavy users."""
    rng = np.random.default_rng([seed, 0])
    c = len(CATEGORIES)
    centre = rng.normal(0, 1, (c, dim))
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    cat = rng.choice(c, items, p=rng.dirichlet(np.full(c, 5.0)))
    vec = 1.2 * centre[cat] + rng.normal(0, 0.6 / np.sqrt(dim), (items, dim))
    rank = rng.permutation(items) + 1
    bias = -alpha * np.log(rank)
    bias -= bias.max()

    def tastes(r):
        fav = r.choice(c, (users, 2))
        mix = r.random(users)[:, None] < 0.5
        t = centre[fav[:, 0]] + np.where(mix, centre[fav[:, 1]], 0.0) * 0.8
        return 1.2 * t / np.linalg.norm(t, axis=1, keepdims=True) + r.normal(0, 0.5 / np.sqrt(dim), (users, dim))

    taste0, taste1 = tastes(rng), tastes(rng)
    activity = views * rng.lognormal(0, 0.8, users) / np.exp(0.32)
    price = np.round(np.exp(rng.normal(3.0, 0.7, items) + 0.15 * cat / c), 2)
    launch = np.where(rng.random(items) < 0.1, rng.integers(1, days, items), 0)
    return_rate = rng.beta(1.5, 12, items)
    series_next = np.full(items, -1)
    for k in range(c):  # a fifth of each category's items in series of four
        own = rng.permutation(np.flatnonzero(cat == k))
        for start in range(0, int(0.2 * len(own)) // 4 * 4, 4):
            chain = own[start:start + 4]
            series_next[chain[:-1]] = chain[1:]
    complement = np.where(rng.random(items) < 0.3, rng.integers(0, items, items), -1)
    complement[complement == np.arange(items)] = -1
    return RecWorld(seed, days, taste0, taste1, drift, activity, vec, bias, cat, price, launch, return_rate,
                    series_next, complement)
