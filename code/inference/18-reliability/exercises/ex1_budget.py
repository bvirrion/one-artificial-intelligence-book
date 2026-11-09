"""Exercise 1: the error budget of a month at three objectives, for a service of 10 requests a second, as requests
that may fail and as minutes of complete outage."""
RATE, DAYS = 10, 30
month = RATE * 86400 * DAYS
print(f"a month: {month:,} requests, {DAYS * 1440:,} minutes")
for objective in (0.99, 0.999, 0.9999):
    budget = (1 - objective) * month
    print(f"objective {objective:.2%}: {budget:9,.0f} requests may fail, "
          f"or {budget / (RATE * 60):6.1f} minutes of complete outage")
