"""Run-rate revenue against revenue over the trailing twelve months, on generated series that
grow at a constant rate a month. Every input here is invented."""

START = 100.0       # revenue in the first month, $M
MONTHS = 36


def series(growth, start=START, months=MONTHS):
    return [start * (1 + growth) ** k for k in range(months)]


def run_rate(monthly, month):
    """The month's revenue times twelve: what a year would bring if nothing changed."""
    return 12 * monthly[month]


def trailing(monthly, month, n=12):
    return sum(monthly[month - n + 1:month + 1])


AT = 23             # the end of the second year
print("growth a month   run-rate   trailing 12 months   next 12 months   run-rate / trailing")
for g in (0.0, 0.02, 0.05, 0.10, 0.20):
    m = series(g)
    rr, ttm, ahead = run_rate(m, AT), trailing(m, AT), trailing(m, AT + 12)
    print(f"{g:14.0%} {rr:10,.0f} {ttm:20,.0f} {ahead:16,.0f} {rr / ttm:21.2f}")
