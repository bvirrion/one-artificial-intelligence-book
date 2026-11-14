"""Weekend problem: one invented developer and model under five rulebooks, as written and as read
on 13 November 2026. Every input is invented; the output is a reading of texts, not advice."""
from datetime import date

P, D = 300e9, 45e12                      # dense parameters and pre-training tokens
RL, SFT = 2.0e25, 0.2e25                 # later training, FLOP
REVENUE = {2025: 380e6, 2026: 610e6}     # gross revenue with affiliates, USD
RELEASE = date(2027, 3, 1)
MARKETS = {"EU", "California", "New York", "South Korea"}     # not offered in China

pre = 6 * P * D
total = pre + RL + SFT
print(f"pre-training 6PD {pre:.3e}; with RL and fine-tuning {total:.3e}")
for line in (1e25, 1e26):
    print(f"  {line:.0e}: pre-training x{pre / line:.3f}, cumulative x{total / line:.3f}")
print(f"  later training that keeps the total at the line: {1e26 - pre:.2e}"
      f" (cut by {total - 1e26:.1e})")
print(f"  stated to two figures: {float(f'{total:.1e}'):.1e}")


def large(when):
    return REVENUE.get(when.year - 1, 0) > 500e6


def table(when):
    frontier = total > 1e26
    return {
        "EU AI Act": "presumed systemic risk (Arts 51, 55); may rebut" if "EU" in MARKETS
        and total > 1e25 and when >= date(2025, 8, 2) else "no duty",
        "California SB 53": ("large frontier developer" if large(when) else "frontier developer")
        if frontier and when >= date(2026, 1, 1) else "no duty",
        "New York RAISE": ("large frontier developer" if large(when) else "frontier developer")
        if frontier and when >= date(2027, 1, 1) else "not in effect" if frontier else "no duty",
        "Korea decree": "criterion 1 met; 2 and 3 to be decided" if total >= 1e26
        and when >= date(2026, 1, 22) else "no duty",
        "China": "not offered to the public there: no duty" if "China" not in MARKETS
        else "assessment and filing if public-opinion attributes",
    }


for when in (RELEASE, date(2026, 3, 1)):
    print(f"\ncoverage on {when} (revenue of {when.year - 1}: ${REVENUE[when.year - 1] / 1e6:.0f}M)")
    for text, verdict in table(when).items():
        print(f"  {text:17} {verdict}")
print(f"\nEO 14110 had it applied: pre-training alone {'above' if pre > 1e26 else 'below'} 10^26")
