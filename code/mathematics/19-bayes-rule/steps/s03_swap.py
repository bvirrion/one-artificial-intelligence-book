"""P(positive | ill) is not P(ill | positive), and the gap depends on the base rate."""
sensitivity = 0.99
specificity = 0.99
print(f"P(positive | ill) = {sensitivity}")
print("base rate   P(ill | positive)")
for prior in (0.0001, 0.001, 0.01, 0.1, 0.5):
    posterior = sensitivity * prior / (sensitivity * prior + (1 - specificity) * (1 - prior))
    print(f"{prior:>9}   {posterior:.4f}")
