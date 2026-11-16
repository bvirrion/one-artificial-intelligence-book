"""The same policy on five sets of 100 starts: what the starts alone do to the score, and
so what an acceptance test run on different starts for each method can mistake for a
difference."""
import acceptance

POLICY = {"shift": 0.0, "dagger": 0}
scores = []
for k in range(5):
    seeds = list(range(1000 + 100 * k, 1100 + 100 * k))
    r = acceptance.result(POLICY, **({"seeds": seeds} if k else {}))    # k = 0: the test's
    scores.append(r.success.sum())
    print(f"starts {seeds[0]}-{seeds[-1]}: {scores[-1]} of 100")
print(f"the same policy: from {min(scores)} to {max(scores)} of 100, "
      f"a spread of {max(scores) - min(scores)} points")
