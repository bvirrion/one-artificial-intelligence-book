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


print("model          team        retrain  upkeep  incidents  toil  monitored")
total = 0.0
for name, team, retrains, hours, incidents, monitored in FLEET:
    t = toil(retrains, hours, incidents)
    total += t
    print(f"{name:14s} {team:10s} {retrains * hours:8.1f} {UPKEEP:7d} "
          f"{incidents * INCIDENT / 12:10.1f} {t:5.1f}  {'yes' if monitored else 'no'}")
print(f"{len(FLEET)} models, {total:.0f} hours a month, "
      f"{total / len(FLEET):.1f} a model")
print(f"in people at 140 hours a month: {total / 140:.2f}")
print("unmonitored:", ", ".join(m[0] for m in FLEET if not m[5]))
