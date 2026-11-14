"""Exercise 8: the filing's quarterly revenue as growth rates, the monthly growth they imply, the
run-rate to trailing ratio that constant growth at that rate gives (s07), against the stated ratio."""
from common import step

f = step("s08_filed.py")
r = step("s07_runrate.py")
q = [r_ for r_ in f["filed"].values() if r_["kind"] == "quarter"]
rev = [float(x["revenue_musd"]) for x in q]
for a, b, x in zip(rev, rev[1:], q[1:], strict=False):
    g = b / a
    print(f"{x['period']}: quarter on quarter {g - 1:+.1%}, a month {g ** (1 / 3) - 1:+.1%}")
g = (rev[-1] / rev[-2]) ** (1 / 3) - 1
m = r["series"](g)
print(f"constant growth of {g:.1%} a month: run-rate / trailing = {r['run_rate'](m, 23) / r['trailing'](m, 23):.2f}")
print(f"Microsoft: $13bn up 175% means about ${13 / 2.75:.1f}bn a year before")
