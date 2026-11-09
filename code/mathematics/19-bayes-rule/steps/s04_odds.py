"""The odds form: posterior odds are prior odds times the likelihood ratio."""
prior = 0.001
ratio = 0.99 / 0.01
prior_odds = prior / (1 - prior)
posterior_odds = prior_odds * ratio
print(f"prior odds {prior_odds:.6f}  (1 to 999)")
print(f"likelihood ratio of a positive: {ratio:.0f}")
print(f"posterior odds {posterior_odds:.6f}  probability {posterior_odds / (1 + posterior_odds):.4f}")
