"""Weekend problem: compare three offers. Invented offers; the volatilities and the yearly chance
of a liquidity event are assumptions. Expected value received by the month of leaving: salary,
plus vested shares at the grant price, times the chance of an event within seven years for the
private offers (with no event the shares are forfeited); refresh grants vest monthly over four
years from their grant. The tenth percentile of the four-year value comes from 10,000 generated
paths per offer, seed 23. Named result: the leaving month at which the ranking changes."""
import numpy as np

OFFERS = {
    "C1 public, refreshed": dict(salary=280_000, grant=360_000, cliff=12, first=0.25, every=3, refresh=90_000,
                                 private=False, hazard=None, vol=0.30),
    "C2 late-stage private": dict(salary=230_000, grant=700_000, cliff=6, first=0.125, every=1, refresh=0,
                                  private=True, hazard=0.25, vol=0.50),
    "C3 early start-up": dict(salary=170_000, grant=1_200_000, cliff=12, first=0.25, every=1, refresh=0,
                              private=True, hazard=0.08, vol=0.90),
}
SEED, PATHS, YEARS = 23, 10_000, 7


def vested(o, m):
    if m < o["cliff"]:
        return 0.0
    last = o["cliff"] + (m - o["cliff"]) // o["every"] * o["every"]
    return min(1.0, o["first"] + (last - o["cliff"]) / (48 - o["cliff"]) * (1 - o["first"]))


def refreshed(o, m):
    return sum(o["refresh"] * min(1.0, (m - g) / 48) for g in (12, 24, 36) if m > g)


def p_event(o):
    return 1 - (1 - o["hazard"]) ** YEARS if o["private"] else 1.0


def expected(o, m):
    return o["salary"] * m / 12 + (o["grant"] * vested(o, m) + refreshed(o, m)) * p_event(o)


def p10(o, rng):
    s = o["vol"] / np.sqrt(12)
    price = np.exp(np.cumsum(rng.normal(-s * s / 2, s, size=(PATHS, 12 * YEARS)), axis=1))
    if o["private"]:
        event = rng.geometric(1 - (1 - o["hazard"]) ** (1 / 12), size=PATHS)
        at = price[np.arange(PATHS), np.minimum(event, 12 * YEARS) - 1]
        equity = np.where(event <= 12 * YEARS, o["grant"] * at, 0)
    else:
        equity = (o["grant"] + refreshed(o, 48)) * price[:, 47]
    return 4 * o["salary"] + equity


print("headline: " + "  ".join(f"{n[:2]} {(o['salary'] + o['grant'] / 4) / 1000:.0f}k" for n, o in OFFERS.items()))
for m in (6, 11, 12, 24, 36, 48):
    print(f"month {m:2}: " + "  ".join(f"{n[:2]} {expected(o, m) / 1000:6.1f}k" for n, o in OFFERS.items()))
leader = [max(OFFERS, key=lambda n: expected(OFFERS[n], m))[:2] for m in range(1, 49)]
changes = [(m, leader[m - 2], leader[m - 1]) for m in range(2, 49) if leader[m - 1] != leader[m - 2]]
print("leader changes:", "; ".join(f"month {m}: {a} -> {b}" for m, a, b in changes))
c1, c2, c3 = OFFERS.values()
print("C1 minus C2 at months 24, 27, 29, 30: "
      + ", ".join(f"{expected(c1, m) - expected(c2, m):,.0f}" for m in (24, 27, 29, 30)))
print(f"C1's refreshes vested by month 48: {refreshed(c1, 48):,.0f}")
print(f"C3's grant for C1's expected four years: {(expected(c1, 48) - 4 * c3['salary']) / p_event(c3):,.0f}")
print(f"C2's P10 above its salary needs a chance above {1 - 0.1 ** (1 / YEARS):.0%} a year")
rng = np.random.default_rng(SEED)
for n, o in OFFERS.items():
    v = p10(o, rng)
    print(f"{n:24} chance of an event in 7 years {p_event(o):.0%}; four years: mean {v.mean() / 1000:6.0f}k, "
          f"P10 {np.percentile(v, 10) / 1000:6.0f}k")
print(f"the ranking changes at month {changes[-1][0]}, and the leader from then on is {changes[-1][2]}")
