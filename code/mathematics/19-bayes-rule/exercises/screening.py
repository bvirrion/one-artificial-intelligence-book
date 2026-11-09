"""The screening programme: predictive values after one and two tests, and shared errors."""
S, C = 0.99, 0.99
TRAIT, SLIP = 0.008, 0.002


def ppv(prior, ratio):
    odds = prior / (1 - prior) * ratio
    return odds / (1 + odds)


def crossing(ratio):
    return 1 / (1 + ratio)


if __name__ == "__main__":
    one = S / (1 - C)
    print(f"likelihood ratio of one positive {one:.0f}, of one negative {(1 - S) / C:.4f}")
    shared = S ** 2 / (TRAIT + (1 - TRAIT) * SLIP ** 2)
    print(f"two positives: independent {one ** 2:.0f}, shared errors {shared:.2f}")
    print("base rate   one test   two, independent   two, shared")
    for prior in (1e-5, 1e-4, 1e-3, 1e-2, 0.05):
        values = (ppv(prior, one), ppv(prior, one ** 2), ppv(prior, shared))
        print(f"{prior:>9}   {values[0]:.4f}     {values[1]:.4f}           {values[2]:.4f}")
    print(f"crossing one half: one test {crossing(one):.4f}, two {crossing(one ** 2):.3e},", end="")
    print(f" shared {crossing(shared):.4f}")
    prior = 1e-3
    npv = C * (1 - prior) / (C * (1 - prior) + (1 - S) * prior)
    print(f"negative predictive value at 0.001: {npv:.6f}")
    better_c, better_s = ppv(prior, S / 0.001), ppv(prior, 0.999 / (1 - C))
    print(f"at 0.001, specificity 0.999: {better_c:.4f}   sensitivity 0.999: {better_s:.4f}")
    million = 1_000_000
    positives = million * (S * prior + (1 - C) * (1 - prior))
    print(f"per million screened at 0.001: {positives:.0f} positives, {million * S * prior:.0f} of them ill")
    print(f"retest the positives: {million * S * S * prior:.0f} ill caught twice,", end="")
    print(f" {million * (1 - C) ** 2 * (1 - prior):.0f} healthy")
    print(f"three independent tests at 0.001: {ppv(prior, one ** 3):.6f}")
