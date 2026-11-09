"""Exercise 4: arc consistency without a solution, then a variable with a singleton."""
from collections import deque


def ac3(neighbours, domains):
    queue = deque((x, y) for x in neighbours for y in neighbours[x])
    while queue:
        x, y = queue.popleft()
        keep = {a for a in domains[x] if any(a != b for b in domains[y])}
        if keep != domains[x]:
            domains[x] = keep
            if not keep:
                return False
            queue.extend((z, x) for z in neighbours[x] if z != y)
    return True


TRIANGLE = {"A": "BC", "B": "AC", "C": "AB"}
if __name__ == "__main__":
    domains = {r: {"red", "green"} for r in TRIANGLE}
    print("two colours:", ac3(TRIANGLE, domains), {r: sorted(d) for r, d in domains.items()})
    domains = {r: {"red", "green"} for r in TRIANGLE}
    domains["A"] = {"red"}
    print("A red:", ac3(TRIANGLE, domains), {r: sorted(d) for r, d in domains.items()})
