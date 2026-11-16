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


before = sum(toil(*m[2:5]) for m in FLEET) / len(FLEET)
incidents = sum(m[4] for m in FLEET) / len(FLEET)
print(f"fleet: {before:.1f} hours a month and {incidents:.2f} incidents a year a model")
print(f"break-even: {break_even(before):.1f} models")
for hours in (10, 15, 20, 30):
    print(f"  toil {hours:2d} hours a month: {break_even(hours):5.1f} models")
for removed in (0.25, 0.5):
    print(f"  {removed:.0%} of incidents removed: "
          f"{break_even(before, removed, incidents):5.1f} models")
for off in (0.1, 0.3, 0.5):
    print(f"  {off:.0%} of models off the paved path: "
          f"{break_even(before, off_path=off):5.1f} models")
