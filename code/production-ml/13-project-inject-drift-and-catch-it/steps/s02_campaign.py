"""The shop's monitoring against a campaign of planted faults (chapter 13)."""
import numpy as np

BUDGET = {  # fault: days after its start by which some page must have fired
    "covariate": 14, "label": 7, "concept": 14,      # three kinds of shift
    "cents": 1, "renamed_category": 1,               # four upstream bugs
    "null_feature": 1, "dropped_join": 1,
    "stale_store": 1, "ring": 3, "bot_burst": 1, "slow_dependency": 1,
    "harmless": None,                                  # must never page
}
FALSE_PER_WEEK = 1.0  # pages a clean week, for the whole set of detectors


def accept(delay, harmless_paged, false_per_week):
    """The verdict and its reasons. `delay` maps each fault to the days from its start
    to the set's first page (None if no page came)."""
    reasons = []
    for fault, budget in BUDGET.items():
        if budget is None:
            continue
        d = delay.get(fault)
        if d is None or d > budget:
            reasons.append(f"{fault}: {'missed' if d is None else f'{d} days'}, "
                           f"budget {budget}")
    if harmless_paged:
        reasons.append("the harmless change paged")
    if false_per_week > FALSE_PER_WEEK:
        reasons.append(f"{false_per_week:.2f} false pages a week, "
                       f"budget {FALSE_PER_WEEK}")
    return ("PASS" if not reasons else "FAIL"), reasons


CAMPAIGN_SEED = 13
FIRST, LAST = 210, 329  # the replayed days; 150-209 are the reference


def stale(o, start):
    """The account store stops refreshing: ages freeze at their value on `start`, and
    accounts or cards created since are unknown (-1)."""
    out = o.copy()
    m = out.day >= start
    for c in ("account_age_days", "card_age_days"):
        v = out.loc[m, c] - (out.loc[m, "day"] - start)
        out.loc[m, c] = np.where(v < 0, -1.0, v)
    return out


def slow(o, start, days=2, share=0.4, seed=0):
    """A slow dependency: for two days 40 % of the store's reads miss their deadline,
    and the service fills the ages with 0, a brand-new account and card (chapter 10)."""
    out = o.copy()
    hit = (out.day >= start) & (out.day < start + days)
    hit &= np.random.default_rng(seed).random(len(out)) < share
    out.loc[hit, ["account_age_days", "card_age_days"]] = 0.0
    return out


FAULTS = {  # fault: (where it happens, lab knob or fault, strength, days it lasts)
    "covariate": ("world", "covariate", 1.0, None),
    "label": ("world", "label", 2.0, None),
    "concept": ("world", "concept", 1.0, None),
    "cents": ("source", "cents", None, None),
    "renamed_category": ("source", "renamed_category", None, None),
    "null_feature": ("serving", "null_feature", None, None),
    "dropped_join": ("serving", "dropped_join", None, None),
    "stale_store": ("serving", stale, None, None),
    "ring": ("world", "ring", 1.0, 14),
    "bot_burst": ("world", "card_testing", None, 3),
    "slow_dependency": ("serving", slow, None, 2),
    "harmless": ("world", "harmless", 1.0, None),
}
rng = np.random.default_rng(CAMPAIGN_SEED)
START = dict(zip(FAULTS, rng.integers(225, 286, len(FAULTS)).tolist(), strict=True))
print("fault              where    start  end  strength  budget (days)")
for f, (where, _, s, days) in FAULTS.items():
    end = START[f] + days - 1 if days else LAST
    print(f"  {f:17s} {where:7s} {START[f]:6d} {end:4d}  {s if s else '-':>8}  "
          f"{'never page' if BUDGET[f] is None else BUDGET[f]}")
