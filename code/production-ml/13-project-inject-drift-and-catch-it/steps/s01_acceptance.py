"""The shop's monitoring against a campaign of planted faults (chapter 13)."""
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


print("fault              budget (days)")
for fault, budget in BUDGET.items():
    print(f"  {fault:17s} {'never page' if budget is None else budget}")
nothing = accept({}, False, 0.0)
print("a set that never pages:", nothing[0], f"({len(nothing[1])} faults missed)")
everything = accept({f: 0 for f in BUDGET}, True, 7.0)
print("a set that always pages:", everything[0])
for reason in everything[1]:
    print("  " + reason)
