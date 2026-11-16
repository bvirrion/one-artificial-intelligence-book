"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
import numpy as np
from lab import expsim
from lab.evalstats import items_for_power

traffic = expsim.make_traffic(seed=0)  # 100,000 users arriving over 14 days, seeded
sessions = expsim.run(traffic)  # everyone sees the current checkout page
users = expsim.per_user(sessions, traffic.n)
SALT = "checkout-v2"  # one salt per experiment
arm = expsim.assign(traffic.user, SALT)  # 0 control, 1 treatment
VARIANTS = {"one-click checkout": expsim.Effect(conversion=0.08, latency_ms=120,
                                               refund=0.03),
            "lighter page": expsim.Effect(conversion=0.05, latency_ms=-20)}
ALLOWED = {"latency": 50.0, "refunds": 0.10}  # +50 ms; +10 % refunds per user


def verdict(u):
    """The OEC must win; no guardrail's harm may exceed its allowance, at 95 %."""
    oec = expsim.difference(u["converted"], arm, relative=True)
    lat = expsim.difference(u["latency"][u["sessions"] > 0], arm[u["sessions"] > 0])
    ref = expsim.difference(u["refunds"], arm, relative=True)
    print(f"  OEC, conversion: lift {oec.estimate:+.4f} "
          f"[{oec.low:+.4f}, {oec.high:+.4f}]")
    print(f"  guardrail latency: {lat.estimate:+.1f} ms "
          f"[{lat.low:+.1f}, {lat.high:+.1f}], allowed +{ALLOWED['latency']:.0f}")
    print(f"  guardrail refunds: {ref.estimate:+.3f} [{ref.low:+.3f}, {ref.high:+.3f}]"
          f", allowed +{ALLOWED['refunds']:.2f}")
    ok = (oec.low > 0, lat.high < ALLOWED["latency"], ref.high < ALLOWED["refunds"])
    return "SHIP" if all(ok) else "DO NOT SHIP: " + ", ".join(
        n for n, good in zip(("no win", "latency", "refunds"), ok, strict=True)
        if not good)


PLAN = {  # written and dated before the test starts
    "hypothesis": "the lighter page raises the share of users who buy",
    "unit": "user, by hash of user id with salt " + SALT,
    "population": "every user, bots removed by the filter before analysis",
    "OEC": "converted, relative lift, two-sided, alpha 0.05, one look on day 14",
    "guardrails": "latency +50 ms, refunds per user +10 %, at 95 %",
    "minimum detectable lift": 0.05, "power": 0.8, "SRM threshold": 0.001}
base = users["converted"][~traffic.bot]
need = items_for_power(np.sqrt(2) * base.std(ddof=1), 0.05 * base.mean())
print(f"plan: a 5 % lift in conversion needs {need:,} users an arm at power 0.8")
for key, value in PLAN.items():
    print(f"  {key}: {value}")
keep = expsim.bot_filter(traffic, arm)
u = expsim.per_user(expsim.run(traffic, arm, VARIANTS["lighter page"]), traffic.n)
chi2, p = expsim.srm(arm[keep])
print(f"report: {np.bincount(arm[keep])[0]:,} and {np.bincount(arm[keep])[1]:,} users "
      f"after the filter; SRM p = {p:.3f} ({'pass' if p > 0.001 else 'STOP'})")
arm = arm[keep]
print("  decision:", verdict({k: v[keep] for k, v in u.items()}))
