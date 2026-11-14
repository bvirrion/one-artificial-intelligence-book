"""Weekend problem: how much of acceptance is noise. The random baselines, the subjective
share each published experiment fits, how sure that fit is, what it implies for the two
committees' correlation, and the share of accepted papers a second committee would reject
at Cortes and Lawrence's estimate and at the fit, and how often a rejected paper is one
of the true best."""
import sys
from pathlib import Path

from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from review import fit, two_committees  # noqa: E402

for year, rate, other in (("2014", 0.25, 0.495), ("2021", 0.227, 0.506)):
    print(f"{year}: random baseline disagree {2 * rate * (1 - rate):.3f}, rejected by the "
          f"other {1 - rate:.3f}; the published {other:.3f} fits {fit(rate, other):.3f}")
low, high = beta.ppf(0.025, 203, 199), beta.ppf(0.975, 204, 198)  # 203 of 401
f_low, f_high = fit(0.227, low), fit(0.227, high)
print(f"2021's 95% interval [{low:.3f}, {high:.3f}] fits shares [{f_low:.3f}, {f_high:.3f}]")
for f in (0.5, fit(0.227, 0.506)):
    sd2 = f / (1 - f)
    sim = two_committees(f)
    print(f"subjective share {f:.2f}: committee correlation {1 / (1 + sd2 / 3):.2f}, "
          f"rejected by the other {sim['rejected by the other']:.3f}, accepted in the true "
          f"top {sim['accepted in the true top']:.3f}")
    missed = (1 - sim["accepted in the true top"]) * 0.227 / (1 - 0.227)
    print(f"  rejected papers that are in the true top 22.7%: {missed:.3f}")
