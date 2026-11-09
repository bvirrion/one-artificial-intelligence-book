import math

PRICE, HOURS = 2.50, 730  # an assumed dollar price of a worker an hour; hours in a month
PEAK, CAPACITY, FLOOR = 400.0, 6.0, 2  # requests/s: the peak, one worker; fewest workers
MEAN = 0.5  # the mean demand over a month, as a share of the peak
SHARE = {"v4": 0.80, "v3": 0.15, "v2": 0.04, "v1": 0.01}  # of this month's requests

print("version  share  workers  cost a month  per million requests")
total = 0.0
for version, share in SHARE.items():
    workers = max(FLOOR, math.ceil(share * PEAK / CAPACITY))  # its peak, at least the floor
    cost = workers * PRICE * HOURS
    requests = share * PEAK * MEAN * HOURS * 3600
    total += cost
    print(f"{version:7}  {share:5.0%}  {workers:7}  {cost:12,.0f}  "
          f"{cost / requests * 1e6:20,.2f}")
one = max(FLOOR, math.ceil(PEAK / CAPACITY)) * PRICE * HOURS
print(f"all four: {total:,.0f} a month; everything on v4 alone: {one:,.0f}")
