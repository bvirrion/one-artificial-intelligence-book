from s04_network import PixelCNN
from s07_test import dependencies


def unseen(deps, i):
    """Earlier pixels that output i cannot see."""
    return [j for j in range(i) if not deps[i, j]]


def draw(deps, i, size=8):
    """o: seen, x: earlier but unseen, *: the pixel itself, .: later."""
    marks = ["o" if deps[i, j] else ("x" if j < i else "*" if j == i else ".")
             for j in range(size * size)]
    return [" ".join(marks[r * size:(r + 1) * size]) for r in range(size)]


if __name__ == "__main__":
    for layers in (5, 11):
        deps = dependencies(PixelCNN(layers=layers))
        i = 4 * 8 + 4  # row 4, column 4
        print(f"{layers + 1} masked layers, output at row 4, column 4:"
              f" {len(unseen(deps, i))} of {i} earlier pixels unseen")
        print("\n".join("  " + line for line in draw(deps, i)))
        total = sum(len(unseen(deps, k)) for k in range(64))
        print(f"  unseen earlier pixels over all 64 outputs: {total} of {64 * 63 // 2}")
