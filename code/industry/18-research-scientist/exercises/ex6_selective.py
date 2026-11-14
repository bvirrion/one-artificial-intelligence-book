"""Exercise 6: with the 2021 fit, how does the overlap between two committees' accepted lists
change as the conference grows more or less selective?"""
from common import step
from noise import agree, fit

s = step("s05_review.py")
e = s["load"]("consistency.csv")[-1]
n, b = int(e["papers"]), int(e["both_accept"])
a1, a2 = b + int(e["first_only"]), b + int(e["second_only"])
rho = fit((a1 + a2) / (2 * n), 2 * b / (a1 + a2))
print(f"rho {rho:.2f} (NeurIPS 2021)")
for p in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
    print(f"acceptance {p:4.0%}: the other committee accepts {agree(p, rho):5.1%} of one's list")
