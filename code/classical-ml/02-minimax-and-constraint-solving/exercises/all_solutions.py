"""Exercise 5: every solution of eight queens, where a lucky first path does not help."""


def plain(n):
    calls, found, placed = 0, 0, []

    def place(row):
        nonlocal calls, found
        calls += 1
        if row == n:
            found += 1
            return
        for col in range(n):
            if all(col != c and abs(col - c) != row - r for r, c in enumerate(placed)):
                placed.append(col)
                place(row + 1)
                placed.pop()

    place(0)
    return found, calls


def forward(n, smallest):
    calls, found = 0, 0

    def place(domains):
        nonlocal calls, found
        calls += 1
        if not domains:
            found += 1
            return
        row = min(domains, key=lambda r: (len(domains[r]), r)) if smallest else min(domains)
        for col in domains[row]:
            kept = {}
            for r, d in domains.items():
                if r != row:
                    safe = {c for c in d if c != col and abs(c - col) != abs(r - row)}
                    if not safe:
                        break
                    kept[r] = safe
            else:
                place(kept)

    place({r: set(range(n)) for r in range(n)})
    return found, calls


if __name__ == "__main__":
    print("plain", plain(8), plain(10))
    print("forward", forward(8, False), forward(10, False))
    print("smallest", forward(8, True), forward(10, True))
