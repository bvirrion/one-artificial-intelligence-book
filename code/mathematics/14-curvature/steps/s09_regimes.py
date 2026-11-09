"""x <- x - factor * c * x multiplies x by (1 - factor * c), every step."""


def run(factor, c=2.0, x=1.0, steps=8):
    trail = [x]
    for _ in range(steps):
        x = x - factor * c * x
        trail.append(x)
    return trail


CASES = ((0.1, "below 1/c"), (0.5, "at 1/c"), (0.8, "between 1/c and 2/c"), (1.0, "at 2/c"), (1.1, "beyond 2/c"))
for factor, name in CASES:
    trail = run(factor)
    print(f"factor {factor}, {name}: multiplier {1 - factor * 2:.1f}")
    print("  ", [round(v, 3) for v in trail])
