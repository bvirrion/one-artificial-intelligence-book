"""Weekend problem: build or wait. The fleet starts at 11 models and grows by g a year.
Month by month over four years: never build, build now, or build in a year. Building
takes the platform team's first six months (step s09's BUILD); from go-live every model
moves on (ONBOARD hours each, once) and then costs AFTER hours a month. Incident losses
beyond their hours are counted at LOSS hours each; the platform removes a share of them."""
import math

import platform_costs as P

HORIZON = 48


def fleet(month, growth):
    return 11 + math.floor(growth * month / 12)


def total(growth, start, removed=0.0, loss_hours=P.LOSS, build=6):
    """Hours over the horizon if the build starts in month `start` (None: never)."""
    loss = P.INCIDENTS * loss_hours / 12
    hours, onboarded = 0.0, 0
    for m in range(HORIZON):
        n = fleet(m, growth)
        live = start is not None and m >= start + build
        if start is not None and m >= start:
            hours += P.TEAM
        if live:
            hours += (n - onboarded) * P.ONBOARD + n * (P.AFTER + (1 - removed) * loss)
            onboarded = n
        else:
            hours += n * (P.BEFORE + loss)
    return hours


print("growth   removed  never    now  in a year   fleet reaches break-even")
for removed in (0.0, 0.5):
    n_star = P.break_even(P.BEFORE, removed, P.INCIDENTS)
    for growth in (0, 4, 8, 12):
        cells = [total(growth, s, removed) / 1000 for s in (None, 0, 12)]
        month = next((m for m in range(HORIZON) if fleet(m, growth) >= n_star), None)
        when = f"month {month}" if month is not None else "not in 4 years"
        print(f"{growth:6d} {removed:8.0%} {cells[0]:6.1f} {cells[1]:6.1f} {cells[2]:9.1f}"
              f"   {n_star:.1f} models, {when}")
print("(thousands of hours over four years)")
least = next(h for h in range(0, 201) if total(4, 0, 0.5, h) < total(4, None, 0.5, h))
print(f"growth 4, half removed: building now beats never from a loss of {least} hours")
print("a three-month build, no incidents removed (thousands of hours):")
for growth in (0, 4, 8, 12):
    cells = [total(growth, s, build=3) / 1000 for s in (0, 12)]
    print(f"  growth {growth:2d}: now {cells[0]:.1f}, in a year {cells[1]:.1f}, "
          f"saving {(total(growth, 0) - total(growth, 0, build=3)) / 1000:.2f} on now")
