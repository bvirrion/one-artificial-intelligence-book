"""Exercise 7: a model that stays at 0.75, evaluated again and again on 200 fresh sums. How
likely is one reading at or above 0.80, and at least one in m readings?"""
from scipy import stats

N, TRUE, LEVEL = 200, 0.75, 0.80
one = stats.binom.sf(round(LEVEL * N) - 1, N, TRUE)  # P(at least 160 right of 200)
print(f"one evaluation reads at or above {LEVEL:.2f}: {one:.4f}")
for m in (5, 10, 40, 100):
    print(f"at least one of {m:3} evaluations: {1 - (1 - one) ** m:.3f}")
