"""Weekend problem: move the job, or wait. Copying D bytes at R takes D / R; egress costs c per GB; a day of delay is
worth v dollars. k jobs that use the same data each wait for the copy and share one bill:
moving pays when the wait W exceeds W* = D / R + c D / (k v)."""

DAY = 86400


def copy_days(tb, gbps):
    return tb * 1e12 * 8 / (gbps * 1e9) / DAY


def break_even(tb, gbps=10, c=0.02, v=1000, k=1):
    return copy_days(tb, gbps) + c * tb * 1e3 / (k * v)


print("Part I: R = 10 Gb/s, c = $0.02/GB, v = $1,000 a day")
for tb in (2, 20, 400):
    print(f"  {tb:3d} TB: copy {copy_days(tb, 10):6.3f} days, bill {0.02 * tb * 1e3 / 1000:5.2f} days,"
          f" W* = {break_even(tb):6.2f} days")
print("Part II: 400 TB used by k jobs")
for gbps in (10, 100):
    print(f"  {gbps:3d} Gb/s: " + ", ".join(f"k = {k}: {break_even(400, gbps, k=k):5.2f}" for k in (1, 4, 16, 1000))
          + f" days; floor {copy_days(400, gbps):.2f}")
print("Part III: the value of a day above which moving 400 TB pays, at 10 Gb/s, for a wait of W days")
for wait in (5, 8, 11, 14):
    print(f"  W = {wait:2d}: v >= ${0.02 * 400e3 / (wait - copy_days(400, 10)):6,.0f} a day")
