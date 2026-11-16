from scipy.stats import norm

FLEET = [  # the shop's models, as their teams describe them (invented for the chapter)
    # name           team         retrains  hours    incidents  monitored
    #                             a month   a retrain  a year
    ("order_risk",    "risk",       1.0,     8,        4,        True),
    ("takeover",      "risk",       1.0,     8,        3,        True),
    ("new_account",   "risk",       1.0,     8,        3,        False),
    ("promo_abuse",   "growth",     1.0,    10,        2,        False),
    ("demand",        "supply",     4.0,     4,        2,        True),
    ("delivery_time", "logistics",  1.0,     6,        2,        True),
    ("returns",       "logistics",  0.5,     8,        1,        False),
    ("search_rank",   "search",     2.0,    12,        3,        True),
    ("recs",          "discovery",  4.0,     6,        3,        True),
    ("review_spam",   "trust",      1.0,     6,        1,        True),
    ("churn",         "crm",        0.25,   16,        1,        True),
]
UPKEEP = 6      # hours a month per model: its own scripts, schedule and dashboards
INCIDENT = 16   # hours of people per incident, found to closed


def toil(retrains, hours, incidents):
    """Hours a month that keep one model running, without improving it."""
    return retrains * hours + UPKEEP + incidents * INCIDENT / 12


INPUTS = {"order_risk": 13, "takeover": 12, "new_account": 12, "promo_abuse": 9,
          "demand": 8, "delivery_time": 10, "returns": 11, "search_rank": 24,
          "recs": 18, "review_spam": 9, "churn": 15}
LABELLED = {"demand", "delivery_time", "search_rank", "recs", "churn", "order_risk",
            "takeover", "new_account", "returns"}  # outcomes the platform can join back


def monitors(name):
    """Chapter 8's monitors for one model: volume, mean score, decision rate, one PSI
    per input, and the matured metric when its outcomes come back."""
    return ["volume", "mean_score", "decision_rate",
            *(f"psi_{i}" for i in range(INPUTS[name])),
            *(["matured_metric"] if name in LABELLED else [])]


total = 0
for name, *_ in FLEET:
    total += len(monitors(name))
    print(f"{name:14s} {len(monitors(name)):3d} monitors")
print(f"fleet: {total} monitors, each checked once a day")
for z in (2.0, 3.0):
    print(f"band of {z} sd: {7 * total * 2 * norm.sf(z):5.1f} false pages a week")
z = norm.isf(1 / (7 * total) / 2)
print(f"one false page a week for the fleet: a band of {z:.2f} sd")
