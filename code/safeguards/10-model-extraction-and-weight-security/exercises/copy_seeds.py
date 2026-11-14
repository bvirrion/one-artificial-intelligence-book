"""Exercise 6: s06's copies at 1,000 queries with two more seeds, to see whether the shapes differ."""
import _path  # noqa: F401
import copycat

for shape in ("text", "full"):
    rows = [copycat.copy(shape, 1000, seed) for seed in (1, 2, 3)]
    print(f"{shape:<5} agreement by seed: " + ", ".join(f"{r['agreement']:.3f}" for r in rows))
