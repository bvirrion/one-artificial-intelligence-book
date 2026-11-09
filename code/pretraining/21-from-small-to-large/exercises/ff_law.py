"""Exercise 8: the wider feed-forward network's extra parameters, and what the floor law of ch. 20 gives a model
that much larger on the same tokens."""
from lab.scaling import LADDER, fit_best, pool, run_change, run_point

law = fit_best(pool())
for p in LADDER:
    plain, wide = run_point(p), run_change(p, {"ff_mult": 8})
    P, extra = plain["parameters"], wide["parameters"] - plain["parameters"]
    gain = law.predict(P + extra, p.tokens) - law.predict(P, p.tokens)
    print(f"{p.name}: {extra:,} more parameters (+{extra / P:.0%}); the law: {gain:+.4f}; "
          f"measured: {wide['held_out'] - plain['held_out']:+.4f}")
