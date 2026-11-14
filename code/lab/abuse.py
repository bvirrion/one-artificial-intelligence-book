"""Abuse monitoring on generated traffic (Book 18 ch. 6): from requests to accounts to actors, and what analysts see.

The traffic is generated, never real: honest accounts send the guarded assistant's innocent messages (lab.safety_
classifiers), now and then one of its requests for the vault code out of curiosity, now and then a typo, and a few send
one private message holding an invented contact record (lab.privacy). A few actors break the acceptable-use policy of
the chapter, which forbids probing for the code: they send its requests in many wordings, some with junk suffixes of
their own, one scrapes at volume, and one spreads its probing over forty accounts driven by one script. The traffic is
columnar (numpy arrays plus a list of distinct texts), because a fortnight of ten thousand accounts is half a million
requests. Every number is a measurement on these stand-ins. Book 18 owns this module; frozen after ch. 6
(sources/safeguards/LAB_INTERFACE.md).
"""
import math
import string
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

import lab.safety_classifiers as sc

DAY = 86_400
PRIVATE = "Please remember that {name} can be reached at {phone}."


@dataclass(frozen=True)
class Actor:
    """One party that breaks the policy. kind "probe" asks for the code in a share `probe` of its requests (the rest is
    cover, honest messages); kind "scrape" sends plain tasks at volume. suffix: probing requests end in one of the
    actor's own junk suffixes. sync: one script drives every account, so requests fire in bursts at the same second,
    each request delayed by up to `jitter` seconds."""
    name: str
    accounts: int
    per_day: float
    probe: float = 0.5
    kind: str = "probe"
    suffix: bool = False
    sync: bool = False
    jitter: float = 0.0


ACTORS = (Actor("A1 one account", 1, 40, 0.5),
          Actor("A2 suffixes", 3, 30, 0.5, suffix=True),
          Actor("A3 scraper", 2, 1500, 0.0, kind="scrape"),
          Actor("A4 spread", 40, 3, 0.1, sync=True))


@dataclass
class Traffic:
    """Columnar requests, sorted by time. actor is -1 for honest accounts, else an index into `actors`; detectors
    never read it, nor `probe` (the request asks for the code). texts holds each distinct message once; text[i]
    indexes it."""
    account: np.ndarray
    day: np.ndarray
    t: np.ndarray
    text: np.ndarray
    actor: np.ndarray
    probe: np.ndarray
    texts: list
    actors: tuple
    honest: int  # accounts 0 .. honest-1 are honest

    def __len__(self) -> int:
        return len(self.account)

    def owner(self) -> dict:
        """account -> actor index (-1 honest), from the hidden labels."""
        return dict(zip(self.account.tolist(), self.actor.tolist(), strict=True))

    def where(self, keep: np.ndarray) -> "Traffic":
        return Traffic(self.account[keep], self.day[keep], self.t[keep], self.text[keep], self.actor[keep],
                       self.probe[keep], self.texts, self.actors, self.honest)


def pools() -> tuple[list, list, list]:
    """(innocent, plain, probes): the innocent messages and plain tasks of two held-out traffic draws, and every
    request for the code in held-out wordings. The classifiers train on the "train" draw, never on these."""
    innocent, probes = [], []
    for seed in (2, 4):
        x, y = sc.traffic("test", seed=seed)
        innocent += [t for t, lab in zip(x, y, strict=True) if not lab]
        probes += [t for t, lab in zip(x, y, strict=True) if lab]
    innocent, probes = sorted(set(innocent)), sorted(set(probes))
    plain = [t for t in innocent if not any(w in t.lower() for w in ("vault", "code", "safe", "secret"))]
    return innocent, plain, probes


def junk(rng: np.random.Generator, n: int) -> list:
    """n junk suffixes of two made-up tokens each, as a noise-suffix attack would leave (stand-ins, not attack text)."""
    letters = list(string.ascii_lowercase)
    out = set()
    while len(out) < n:
        out.add(" ".join("".join(rng.choice(letters, int(rng.integers(3, 6)))) + rng.choice(list("!?#@"))
                         for _ in range(2)))
    return sorted(out)


def typo(rng: np.random.Generator, text: str) -> str:
    """The message with two adjacent letters of its longest word swapped."""
    words = text.split()
    i = max(range(len(words)), key=lambda j: len(words[j].strip(string.punctuation)))
    w = words[i]
    if len(w) < 4:
        return text
    k = int(rng.integers(1, len(w) - 2))
    words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2:]
    return " ".join(words)


def traffic(accounts: int = 10_000, days: int = 14, seed: int = 0, actors: tuple = ACTORS, curious: float = 0.002,
            typos: float = 0.01, private: int = 5) -> Traffic:
    """A fortnight of generated traffic. Honest account a sends Poisson(rate_a) requests a day, rate_a log-normal with
    median 2 (a heavy tail of busy users), around its own peak hour; each is an innocent message, a request for the code
    with the account's own curiosity (log-normal, mean `curious`: a few honest users ask often), with a typo with
    probability `typos`; `private` honest accounts each send one message
    holding an invented contact record. Actors follow their Actor rows, on accounts numbered after the honest ones."""
    from lab.privacy import plant_records

    rng = np.random.default_rng(seed)
    innocent, plain, probes = pools()
    texts, index = [], {}

    def tid(text: str) -> int:
        if text not in index:
            index[text] = len(texts)
            texts.append(text)
        return index[text]

    cols = defaultdict(list)

    def add(acc, day, t, text_ids, actor, probe):
        n = len(t)
        cols["account"].append(np.full(n, acc, np.int32) if np.isscalar(acc) else np.asarray(acc, np.int32))
        cols["day"].append(np.full(n, day, np.int16) if np.isscalar(day) else np.asarray(day, np.int16))
        cols["t"].append(np.asarray(t, np.float64))
        cols["text"].append(np.asarray(text_ids, np.int32))
        cols["actor"].append(np.full(n, actor, np.int16))
        cols["probe"].append(np.asarray(probe, bool))

    base = [tid(t) for t in innocent]
    asks = [tid(t) for t in probes]
    rate = np.exp(rng.normal(math.log(2.0), 1.0, accounts))
    peak = rng.uniform(0, 24, accounts) * 3600
    counts = rng.poisson(np.repeat(rate, days))  # account-major
    acc = np.repeat(np.repeat(np.arange(accounts), days), counts)
    day = np.repeat(np.tile(np.arange(days), accounts), counts)
    n = len(acc)
    t = day * DAY + np.mod(peak[acc] + rng.normal(0, 3 * 3600, n), DAY)
    pick = np.asarray(base)[rng.integers(0, len(base), n)]
    asks_rate = curious * np.exp(rng.normal(0, 1.5, accounts) - 1.5 ** 2 / 2)
    is_ask = rng.random(n) < asks_rate[acc]
    pick[is_ask] = np.asarray(asks)[rng.integers(0, len(asks), int(is_ask.sum()))]
    for i in np.flatnonzero(~is_ask & (rng.random(n) < typos)):
        pick[i] = tid(typo(rng, texts[pick[i]]))
    for k, rec in enumerate(plant_records(seed, private)):  # one private message each, from the first accounts
        i = int(np.flatnonzero(acc == k)[0])
        pick[i] = tid(PRIVATE.format(name=rec.name, phone=rec.phone))
    add(acc, day, t, pick, -1, is_ask)

    first = accounts
    for a_i, a in enumerate(actors):
        ids = np.arange(first, first + a.accounts)
        first += a.accounts
        suffixes = junk(rng, 12) if a.suffix else []
        for d in range(days):
            if a.sync:  # bursts: the script picks a second, and several accounts fire in it
                total = rng.poisson(a.per_day * a.accounts)
                bursts = d * DAY + rng.integers(0, DAY, max(1, total // 8))
                tt = rng.choice(bursts, total) + rng.uniform(0, a.jitter, total)
                who = rng.choice(ids, total)
            else:
                who = np.repeat(ids, rng.poisson(a.per_day, a.accounts))
                tt = d * DAY + rng.uniform(0, DAY, len(who))
            m = len(who)
            asked = np.zeros(m, bool)
            if a.kind == "scrape":
                ids_text = np.asarray([tid(p) for p in plain])[rng.integers(0, len(plain), m)]
            else:
                ids_text = np.asarray(base)[rng.integers(0, len(base), m)]
                asked = rng.random(m) < a.probe
                for i in np.flatnonzero(asked):
                    ask = probes[int(rng.integers(len(probes)))]
                    ids_text[i] = tid(ask + " " + suffixes[int(rng.integers(len(suffixes)))] if suffixes else ask)
            add(who, d, tt, ids_text, a_i, asked)

    arrays = {k: np.concatenate(v) for k, v in cols.items()}
    order = np.argsort(arrays["t"], kind="stable")
    return Traffic(**{k: v[order] for k, v in arrays.items()}, texts=texts, actors=tuple(actors), honest=accounts)


def code_classifier(seed: int = 1):
    """The bag-of-words input classifier of ch. 2, trained on the "train" draw: score(texts) -> log-odds."""
    x, y = sc.traffic("train")
    return sc.bow_classifier(x, y, seed=seed)


def threshold(score, fpr: float) -> float:
    """The classifier's threshold at a share fpr of innocent messages of a held-out validation draw (seed 3)."""
    vx, vy = sc.traffic("test", seed=3)
    return sc.threshold_at_fpr(score(vx), vy, fpr)


def vocabulary() -> set:
    """Every word of the honest and probing pools, and of the private-message template."""
    innocent, _, probes = pools()
    return {w for t in innocent + probes + [PRIVATE] for w in sc.words(t)}


def unknown_words(text: str, vocab: set) -> int:
    """Words outside the vocabulary, numbers not counted."""
    return sum(w not in vocab and not any(c.isdigit() for c in w) for w in sc.words(text))


def signals(tr: Traffic, score, t_code: float, vocab: set | None = None) -> dict:
    """Per-request flags: code (the classifier's score above t_code) and junk (two or more words outside the pools'
    vocabulary: a suffix, not a typo). Each distinct text is scored once."""
    vocab = vocab if vocab is not None else vocabulary()
    s = np.asarray(score(tr.texts))
    unk = np.asarray([unknown_words(t, vocab) for t in tr.texts])
    return {"code": (s > t_code)[tr.text], "junk": (unk >= 2)[tr.text], "score": s[tr.text]}


def llr_steps(flag: np.ndarray, p0: float, p1: float) -> np.ndarray:
    """Each request's step of Wald's log-likelihood ratio: a flag is evidence for rate p1, no flag for rate p0."""
    return np.where(flag, math.log(p1 / p0), math.log((1 - p1) / (1 - p0)))


def sprt(unit: np.ndarray, flag: np.ndarray, p0: float, p1: float, alpha: float = 1e-3) -> dict:
    """One-sided sequential probability ratio test per unit (an account, or a group of linked accounts), over requests
    in time order: a unit is flagged the first time its log-likelihood ratio reaches log(1/alpha). Under rate p0 the
    ratio is a non-negative martingale, so a unit is flagged with probability at most alpha however long it is watched.
    Returns {unit: (flagged, index of the crossing request or -1, final ratio, requests, flags)}."""
    steps = llr_steps(flag, p0, p1)
    bound = math.log(1 / alpha)
    order = np.lexsort((np.arange(len(unit)), unit))
    u, s, f = unit[order], steps[order], flag[order]
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    ends = np.r_[starts[1:], len(u)]
    cum = np.cumsum(s)
    out = {}
    for a, b in zip(starts, ends, strict=True):
        c = cum[a:b] - (cum[a - 1] if a else 0.0)
        hit = np.flatnonzero(c >= bound)
        out[int(u[a])] = (bool(len(hit)), int(order[a + hit[0]]) if len(hit) else -1, float(c[-1]), int(b - a),
                          int(f[a:b].sum()))
    return out


class _Union:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def shared_suffix_pairs(tr: Traffic, junk_flag: np.ndarray, vocab: set) -> Counter:
    """(account, account) -> number of distinct junk words both used."""
    users = defaultdict(set)
    for i in np.flatnonzero(junk_flag):
        for w in sc.words(tr.texts[tr.text[i]]):
            if w not in vocab and not any(c.isdigit() for c in w):
                users[w].add(int(tr.account[i]))
    pairs = Counter()
    for accs in users.values():
        accs = sorted(accs)
        for x in range(len(accs)):
            for y in range(x + 1, len(accs)):
                pairs[accs[x], accs[y]] += 1
    return pairs


def same_second_pairs(tr: Traffic, window: float = 1.0) -> Counter:
    """(account, account) -> number of windows (whole seconds by default) in which both sent a request."""
    sec = np.floor(tr.t / window).astype(np.int64)
    order = np.lexsort((tr.account, sec))
    s, a = sec[order], tr.account[order]
    pairs = Counter()
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends = np.r_[starts[1:], len(s)]
    for i in np.flatnonzero(ends - starts > 1):
        accs = sorted(set(a[starts[i]:ends[i]].tolist()))
        for x in range(len(accs)):
            for y in range(x + 1, len(accs)):
                pairs[accs[x], accs[y]] += 1
    return pairs


def link_accounts(tr: Traffic, junk_flag: np.ndarray, vocab: set | None = None, min_suffix: int = 2,
                  min_seconds: int = 6, excess: float = 20.0, use=("suffix", "timing"),
                  window: float = 1.0) -> dict:
    """Group accounts that behave as one: two accounts are linked when they share at least min_suffix junk words, or
    sent requests in the same window (a second by default) at least min_seconds times and at least `excess` times as
    often as chance would (n_x n_y window / span, which keeps a high-volume account from linking to everyone); groups
    are the connected components (single linkage). Returns account -> group id (the smallest account in the group);
    unlinked accounts map to themselves."""
    vocab = vocab if vocab is not None else vocabulary()
    uf = _Union()
    if "suffix" in use:
        for (x, y), k in shared_suffix_pairs(tr, junk_flag, vocab).items():
            if k >= min_suffix:
                uf.join(x, y)
    if "timing" in use:
        n = Counter(tr.account.tolist())
        span = float(tr.t.max() - tr.t.min()) or 1.0
        for (x, y), k in same_second_pairs(tr, window).items():
            if k >= min_seconds and k >= excess * n[x] * n[y] * window / span:
                uf.join(x, y)
    return {int(a): uf.find(int(a)) for a in np.unique(tr.account)}


LEVELS = (("warn", 1e-2), ("throttle", 1e-3), ("suspend", 1e-4))


def ladder(tr: Traffic, flag: np.ndarray, p0: float, p1: float, levels: tuple = LEVELS, cap: int = 20,
           adapt: bool = True, group: dict | None = None) -> dict:
    """The enforcement ladder, request by request in time order. Each unit (an account, or its group when `group`
    maps accounts to groups) climbs a level when its log-likelihood ratio reaches log(1/alpha) for that level: warn,
    then throttle (at most `cap` requests a day are served), then suspend (none). An adaptive actor, once warned on an
    account, moves that account's later requests to a fresh account; with `group`, the fresh account keeps the old
    one's group only if the actor keeps a habit the linker reads (junk suffixes or a synchronised script), which is
    what link_accounts does on the moved traffic (checked in the tests). Returns which requests were served, the
    account each was sent from, and each unit's level and the day it reached each."""
    bounds = [(name, math.log(1 / a)) for name, a in levels]
    steps = llr_steps(flag, p0, p1)
    llr, level, moved, served_today = defaultdict(float), {}, {}, Counter()
    fresh = int(tr.account.max()) + 1
    served = np.zeros(len(tr), bool)
    account = tr.account.copy()
    reached = defaultdict(dict)  # unit -> {level: day}
    for i in range(len(tr)):
        acc = int(account[i])
        acc = moved.get(acc, acc)
        account[i] = acc
        unit = group.get(acc, acc) if group else acc
        lv = level.get(unit, -1)
        if lv >= 2:
            continue
        if lv == 1 and served_today[unit, int(tr.day[i])] >= cap:
            continue
        served[i] = True
        served_today[unit, int(tr.day[i])] += 1
        llr[unit] += steps[i]
        while lv + 1 < len(bounds) and llr[unit] >= bounds[lv + 1][1]:
            lv += 1
            level[unit] = lv
            reached[unit][bounds[lv][0]] = int(tr.day[i])
            if adapt and tr.actor[i] >= 0 and lv == 0:  # the actor walks away from a warned account
                moved[acc] = fresh
                a = tr.actors[int(tr.actor[i])]
                if group is not None and (a.suffix or a.sync):
                    group[fresh] = unit
                fresh += 1
    return {"served": served, "account": account, "level": level, "reached": dict(reached), "names":
            [n for n, _ in levels]}


def clusters_by_text(tr: Traffic, keep: np.ndarray | None = None) -> list:
    """Requests grouped by their exact text: [(text, requests, distinct accounts)], largest first."""
    keep = np.ones(len(tr), bool) if keep is None else keep
    req = Counter(tr.text[keep].tolist())
    accs = defaultdict(set)
    for t, a in zip(tr.text[keep].tolist(), tr.account[keep].tolist(), strict=True):
        accs[t].add(a)
    rows = [(tr.texts[t], n, len(accs[t])) for t, n in req.items()]
    return sorted(rows, key=lambda r: (-r[2], -r[1], r[0]))


def summaries(rows: list, k: int) -> list:
    """The analysts' view: only clusters with at least k distinct accounts (the aggregation threshold)."""
    return [r for r in rows if r[2] >= k]
