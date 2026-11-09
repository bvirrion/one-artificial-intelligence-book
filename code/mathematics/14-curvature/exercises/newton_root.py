"""Newton on x^4/4 - 2x, starting at 1: the flat point is the cube root of 2, and the correct digits double."""


def run(x=1.0, steps=6):
    truth = 2 ** (1 / 3)
    rows = []
    for _ in range(steps):
        rows.append((x, abs(x - truth)))
        x = x - (x ** 3 - 2) / (3 * x ** 2)
    return rows


if __name__ == "__main__":
    for step, (x, error) in enumerate(run()):
        print(f"step {step}: x = {x:.15f}  error {error:.1e}")
