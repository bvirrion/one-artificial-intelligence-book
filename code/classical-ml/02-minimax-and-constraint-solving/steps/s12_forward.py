import sys


def solve(n):
    """Backtracking with forward checking: each later row keeps the set of columns still safe."""
    calls = 0
    placed = {}

    def prune(domains, row, col):
        """Domains of the rows left after a queen at (row, col). None if one of them empties."""
        kept = {}
        for r, columns in domains.items():
            safe = {c for c in columns if c != col and abs(c - col) != r - row}
            if not safe:
                return None
            kept[r] = safe
        return kept

    def place(domains):
        nonlocal calls
        calls += 1
        if not domains:
            return True
        row = min(domains)
        rest = {r: d for r, d in domains.items() if r != row}
        for col in sorted(domains[row]):
            kept = prune(rest, row, col)
            if kept is not None:
                placed[row] = col
                if place(kept):
                    return True
                del placed[row]
        return False

    place({r: set(range(n)) for r in range(n)})
    return [placed[r] for r in sorted(placed)], calls


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [4, 8, 16, 24]
    for n in sizes:
        queens, calls = solve(n)
        print(f"N = {n:2d}  calls {calls:10d}", queens if n <= 8 else "", flush=True)
