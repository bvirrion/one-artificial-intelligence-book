"""Shared pieces of chapter 11's exercises, problem and figures: the fleet, its toil,
and the platform's cost model (steps s01, s09 and s10)."""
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


LOSS = 50       # an incident's business loss, in hours at $100 an hour
EXCEPTION = 2   # hours a month an off-path model costs the platform team


def break_even(before, removed=0.0, incidents=0.0, off_path=0.0):
    """The fleet size above which the platform costs less: its fixed hours a month over
    what each model saves. A share `removed` of `incidents` a model-year no longer
    happens; a share `off_path` of models cannot use the paved path."""
    fixed = BUILD / MONTHS + TEAM
    saving = before - AFTER - ONBOARD / MONTHS + removed * incidents * LOSS / 12
    saving = (1 - off_path) * saving - off_path * EXCEPTION
    return fixed / saving if saving > 0 else float("inf")



def monthly(n, before, removed=0.0, incidents=0.0, off_path=0.0):
    """Hours a month for n models, without and with the platform, in the terms of
    break_even: the fixed hours plus what the models still cost."""
    fixed = BUILD / MONTHS + TEAM
    saving = before - AFTER - ONBOARD / MONTHS + removed * incidents * LOSS / 12
    saving = (1 - off_path) * saving - off_path * EXCEPTION
    return n * before, fixed + n * (before - saving)


BEFORE = sum(toil(*m[2:5]) for m in FLEET) / len(FLEET)
INCIDENTS = sum(m[4] for m in FLEET) / len(FLEET)
