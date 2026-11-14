"""The success criteria, written as an eval: each a measure on a set of documents and the
threshold it must clear, judged on the lower end of a Wilson interval at 95 %."""
import hashlib
import json

from customer import MIX
from lab.evalstats import mean_ci

AGREED = {"all": ("straight", 0.90), "each kind": ("straight", 0.80),
          "weight": ("weight", 0.99)}  # agreed with the customer before building


def fingerprint(criteria):
    return hashlib.sha256(json.dumps(criteria, sort_keys=True).encode()).hexdigest()[:12]


def verdict(scores, threshold, interval=True):
    """met if the interval is above the threshold, missed if below, open if it straddles;
    with interval=False, met or missed by the estimate alone."""
    if not scores:
        return "no data", None
    iv = mean_ci(scores, method="wilson")
    low, high = (iv.low, iv.high) if interval else (iv.estimate, iv.estimate)
    word = "met" if low >= threshold else "missed" if high < threshold else "open"
    return word, iv


def judge(graded, criteria=AGREED, interval=True):
    """(label, measure, threshold, n, verdict, interval) for each criterion, on graded
    (kind, straight, weight) triples."""
    column = {"straight": 1, "weight": 2}
    rows = []
    for name, (measure, threshold) in criteria.items():
        if name == "each kind":
            groups = {k: [g for g in graded if g[0] == k] for k in MIX}
        elif name in ("all", "weight"):
            groups = {name: graded}
        else:  # a criterion on one kind
            groups = {name: [g for g in graded if g[0] == name]}
        for label, docs in groups.items():
            scores = [g[column[measure]] for g in docs]
            rows.append((label, measure, threshold, len(scores),
                         *verdict(scores, threshold, interval)))
    return rows
