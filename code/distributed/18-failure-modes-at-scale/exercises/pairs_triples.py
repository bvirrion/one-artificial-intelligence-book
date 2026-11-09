"""Exercise 6: redundancy by two and by three. A machine's result is wrong with probability q, independently; we
compare copies. Pairs see a disagreement; triples also vote, so they can say which copy is wrong and keep the step."""
from itertools import product

q = 0.01
pair_detect = 1 - (1 - q) ** 2  # some copy wrong; the two copies differ unless both are wrong the same way
both = q * q
triple_fix = sum(
    (q if a else 1 - q) * (q if b else 1 - q) * (q if c else 1 - q) for a, b, c in product((0, 1), repeat=3)
    if a + b + c == 1)
print(f"q {q}: pairs see a fault in {pair_detect:.4f} of steps; both copies wrong {both:.0e}")
print(f"triples: exactly one copy wrong, the vote fixes it, in {triple_fix:.4f} of steps; two or more wrong "
      f"{3 * q * q * (1 - q) + q**3:.1e}")
print("machines per useful copy: pairs 2, triples 3")
