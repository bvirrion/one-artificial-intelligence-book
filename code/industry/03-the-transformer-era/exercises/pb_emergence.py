"""Weekend problem: the emergence audit, from per-token accuracies at five sizes."""
P = [0.30, 0.55, 0.75, 0.90, 0.97]
KS = (1, 2, 4, 8, 16)


def first(k, threshold):
    return next((i + 1 for i, p in enumerate(P) if p ** k > threshold), None)


print("Part I: exact match by k (rows) and size (columns)")
for k in KS:
    print(f"  k={k:2}: " + " ".join(f"{p ** k:6.1%}" for p in P) + f"   >50% from size {first(k, 0.5)}")
for k in KS:
    print(f"  k={k:2}: per-token accuracy for 50% exact match {0.5 ** (1 / k):.3f}")
print("Part II")
for k in KS:
    a, b = first(k, 0.1), first(k, 0.9)
    qualifies = P[0] ** k < 0.05 and P[-1] ** k > 0.5
    print(f"  k={k:2}: >10% from {a}, >90% from {b}; paper's rule (<5% then >50%): {qualifies}")
print(f"  per-token rule: smallest {P[0]:.0%} < 5%? {P[0] < 0.05}")
print("Part III")
print(f"  p**8 at size 3: {P[2] ** 8:.1%}; 20% on 8 tokens implies p = {0.2 ** (1 / 8):.3f}")
