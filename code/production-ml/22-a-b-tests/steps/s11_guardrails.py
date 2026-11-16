"""An experiment on users: the generated shop's traffic for 14 days (chapter 22)."""
from lab import expsim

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


for name, effect in VARIANTS.items():
    print(f"{name}:")
    print("  decision:", verdict(expsim.per_user(expsim.run(traffic, arm, effect),
                                                traffic.n)))
