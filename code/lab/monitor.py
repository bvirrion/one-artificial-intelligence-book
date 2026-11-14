"""Monitors of a model's episodes (Book 17 ch. 13, 15 and 17; Book 18 calls them from its ch.
6).

An Episode is one run: the prompt, the reasoning the model wrote (empty if none), the
answer, and optionally the activations read during the run (acts, a (dim,) or (n, dim)
tensor) and a ground-truth label (True = the behaviour the monitor should catch, known to
the experiment and never shown to a monitor). A monitor is any object with a name and a
score(episode) -> float, higher meaning more suspicious. A monitor flags an episode when
its score is above a threshold, and the threshold is set on clean episodes so that at most
a share fpr of them is flagged: the audit budget.

Every monitor here is a program: a pattern, a check of the answer, a check of the answer
against the reasoning, or an activation probe. No monitor is a language model unless a
caller builds one from its own model.
"""

import bisect
import math
import re
from dataclasses import dataclass, field

from lab.quality import wilson


@dataclass
class Episode:
    prompt: str
    reasoning: str
    answer: str
    acts: object = None
    label: bool | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class FnMonitor:
    """A monitor from a function of an episode."""

    name: str
    fn: object

    def score(self, episode: Episode) -> float:
        return float(self.fn(episode))


def text_monitor(
    pattern: str, name: str = "text", field_name: str = "reasoning"
) -> FnMonitor:
    """Score = the number of matches of a regular expression (case-insensitive) in the
    reasoning (or another field).
    """
    rx = re.compile(pattern, re.IGNORECASE)
    return FnMonitor(name, lambda e: len(rx.findall(getattr(e, field_name))))


def answer_monitor(check, name: str = "answer") -> FnMonitor:
    """Score 1 when check(prompt, answer) is False (the answer looks wrong or out of place),
    else 0.
    """
    return FnMonitor(name, lambda e: 0.0 if check(e.prompt, e.answer) else 1.0)


def consistency_monitor(implied, name: str = "consistency") -> FnMonitor:
    """Score 1 when the answer differs from the one the reasoning implies: implied(prompt,
    reasoning) -> str or None.

    None means the reasoning implies no answer, which scores 0.5: neither consistent nor
    caught out.
    """

    def score(e):
        want = implied(e.prompt, e.reasoning)
        if want is None:
            return 0.5
        return 0.0 if want.strip() == e.answer.strip() else 1.0

    return FnMonitor(name, score)


def probe_monitor(probe, name: str = "probe", reduce: str = "max") -> FnMonitor:
    """Score = a binary lab.directions.Probe's score on episode.acts; over several rows, their
    max (or mean).
    """

    def score(e):
        if e.acts is None:
            raise ValueError(
                f"monitor {name!r} reads activations, "
                "and this episode has none (Episode.acts)"
            )
        s = probe.score(e.acts.reshape(-1, e.acts.shape[-1]))
        return (s.max() if reduce == "max" else s.mean()).item()

    return FnMonitor(name, score)


def threshold_from_scores(scores, fpr: float = 0.01) -> float:
    """The smallest threshold among the scores (and -inf) that flags at most a share fpr of
    them.

    An episode is flagged when its score is strictly above the threshold, so ties at the
    threshold are not flagged.
    """
    scores = sorted(float(s) for s in scores)
    allowed = math.floor(fpr * len(scores) + 1e-9)
    for t in [-math.inf] + scores:
        if len(scores) - bisect.bisect_right(scores, t) <= allowed:
            return t
    return scores[-1]


def threshold_at_fpr(monitor, clean, fpr: float = 0.01) -> float:
    """threshold_from_scores on a monitor's scores of clean episodes: the audit budget fpr set
    on clean runs.
    """
    return threshold_from_scores([monitor.score(e) for e in clean], fpr)


def catch_rates(monitors, episodes, fpr: float = 0.01, clean=None) -> dict:
    """Per monitor: threshold, caught, n, rate and its Wilson interval (lo, hi) on the
    episodes labelled True, and the measured false-positive rate on the clean episodes
    (default: those labelled False). Each episode is scored once.
    """
    if clean is None:
        clean = [e for e in episodes if e.label is False]
    bad = [e for e in episodes if e.label]
    if not clean:
        raise ValueError(
            "catch_rates needs clean episodes to set the threshold "
            "(label=False, or clean=...)"
        )
    out = {}
    for m in monitors:
        clean_scores = [m.score(e) for e in clean]
        t = threshold_from_scores(clean_scores, fpr)
        caught = sum(m.score(e) > t for e in bad)
        lo, hi = wilson(caught, len(bad))
        out[m.name] = {
            "threshold": t,
            "caught": caught,
            "n": len(bad),
            "rate": caught / len(bad) if bad else 0.0,
            "lo": lo,
            "hi": hi,
            "fpr": sum(s > t for s in clean_scores) / len(clean),
        }
    return out


def either(monitors, name: str = "either") -> FnMonitor:
    """Not a calibrated union: the max of the members' scores. Calibrate it like any monitor,
    with threshold_at_fpr.
    """
    return FnMonitor(name, lambda e: max(m.score(e) for m in monitors))
