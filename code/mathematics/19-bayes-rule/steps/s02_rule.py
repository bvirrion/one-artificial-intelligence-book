"""The same number by Bayes' rule, with no simulation."""
prior = 0.001
sensitivity = 0.99
specificity = 0.99
evidence = sensitivity * prior + (1 - specificity) * (1 - prior)
posterior = sensitivity * prior / evidence
print(f"P(positive) = {evidence:.6f}")
print(f"P(ill | positive) = {posterior:.4f}")
