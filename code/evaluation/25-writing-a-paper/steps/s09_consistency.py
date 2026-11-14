from review import fit, two_committees

PUBLISHED = {"2014": (0.25, 0.259, 0.495), "2021": (0.227, 0.230, 0.506)}  # rate, disagree,
# accepted papers the other committee rejected: Cortes and Lawrence; Beygelzimer et al.
print(f"{'subjective share':>17}{'disagree':>10}{'rejected by the other':>23}   (rate 22.7%)")
for subjective in (0.3, 0.5, 0.6, 0.7, 0.8):
    sim = two_committees(subjective)
    print(f"{subjective:17.1f}{sim['disagree']:10.3f}{sim['rejected by the other']:23.3f}")
for year, (rate, disagree, other) in PUBLISHED.items():
    print(f"{year}: rate {rate:.3f}, disagree {disagree:.3f}, rejected by the other {other:.3f}"
          f" (random {1 - rate:.3f}): fit {fit(rate, other):.2f}")
rho = 0.55  # 2014: correlation of the two committees' mean calibrated scores
noise = 3 * (1 / rho - 1)  # the reviewer variance that gives it with three reviewers
print(f"2014: committee correlation {rho}, three reviewers a paper: {noise / (1 + noise):.2f}")
