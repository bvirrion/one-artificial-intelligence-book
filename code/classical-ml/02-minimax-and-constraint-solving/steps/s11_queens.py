import sys


def solve(n):
    """Put one queen per row, left to right, undoing a choice when no column is left."""
    calls = 0
    placed = []

    def place(row):
        nonlocal calls
        calls += 1
        if row == n:
            return True
        for col in range(n):
            if all(col != c and abs(col - c) != row - r for r, c in enumerate(placed)):
                placed.append(col)
                if place(row + 1):
                    return True
                placed.pop()
        return False

    place(0)
    return list(placed), calls


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [4, 8, 16, 24]
    for n in sizes:
        queens, calls = solve(n)
        print(f"N = {n:2d}  calls {calls:10d}", queens if n <= 8 else "", flush=True)
