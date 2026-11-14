from collections import Counter

from describe import ANOTHER, replies, rubric

print("rubric: one point per fact stated right (first letter, last letter, plural)")
test = replies(1000, seed=2)
one = [rubric(w, r) == 3 for w, r, _ in test]
two = [rubric(w, r, ANOTHER) == 3 for w, r, _ in test]
gold = [g == 3 for *_, g in test]
print(f"pass rate  program {sum(one) / 1000:.3f}  second program {sum(two) / 1000:.3f}"
      f"  truth {sum(gold) / 1000:.3f}")
print(f"the two programs disagree on {sum(a != b for a, b in zip(one, two, strict=True))}"
      " of 1000 replies")
cases = Counter((a, b, g) for a, b, g in zip(one, two, gold, strict=True) if a != b)
for (a, b, g), n in sorted(cases.items()):
    print(f"  program {a!s:<5} second {b!s:<5} truth {g!s:<5} {n}")
for w, r, _ in test:
    if (rubric(w, r) == 3) != (rubric(w, r, ANOTHER) == 3) and "Sure" not in r:
        print(f"  e.g. {w}: {r}")
        break
