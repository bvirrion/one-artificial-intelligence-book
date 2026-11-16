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


BUILD = 2 * 140 * 6   # hours to build: two engineers for six months
TEAM = 2 * 140        # hours a month to run it: the same two engineers
ONBOARD = 20          # hours to move one model onto it
AFTER = 4             # hours a month a model still needs: its config, its pages
MONTHS = 36           # the horizon over which the build is paid back


def per_month(n, before, after=AFTER):
    """Hours a month for n models, without and with the platform (build and onboarding
    spread over the horizon)."""
    without = n * before
    with_ = (BUILD + n * ONBOARD) / MONTHS + TEAM + n * after
    return without, with_


before = sum(toil(*m[2:5]) for m in FLEET) / len(FLEET)
print(f"toil a model: {before:.1f} hours a month without, {AFTER} with")
print("models  without  with platform")
for n in (5, 11, 15, 20, 25, 30, 40):
    without, with_ = per_month(n, before)
    print(f"{n:6d} {without:8.0f} {with_:14.0f}")
