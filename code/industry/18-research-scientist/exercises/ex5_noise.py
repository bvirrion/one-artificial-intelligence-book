"""Exercise 5: fit the correlation between two committees' scores to each NeurIPS experiment,
and split each score's variance into the paper's part and the committee's."""
from common import step
from noise import agree, fit

s = step("s05_review.py")
for e in s["load"]("consistency.csv"):
    n, b = int(e["papers"]), int(e["both_accept"])
    a1, a2 = b + int(e["first_only"]), b + int(e["second_only"])
    p, target = (a1 + a2) / (2 * n), 2 * b / (a1 + a2)
    rho = fit(p, target)
    print(f"{e['year']}: rate {p:.1%}, other accepts {target:.1%} -> rho {rho:.2f};",
          f"paper {rho:.0%} of a score's variance, committee {1 - rho:.0%};",
          f"check {agree(p, rho):.1%}")
