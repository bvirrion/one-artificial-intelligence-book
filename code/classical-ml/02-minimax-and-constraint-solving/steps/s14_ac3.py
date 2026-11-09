from collections import deque

NEIGHBOURS = {
    "A": "BCD",
    "B": "ACE",
    "C": "ABDE",
    "D": "ACF",
    "E": "BCFG",
    "F": "DEG",
    "G": "EF",
}
COLOURS = {"red", "green", "blue"}


def revise(domains, x, y):
    """Remove from x each colour that leaves y no different colour. True if x changed."""
    keep = {a for a in domains[x] if any(a != b for b in domains[y])}
    changed = keep != domains[x]
    domains[x] = keep
    return changed


def ac3(domains):
    checks = 0
    queue = deque((x, y) for x in NEIGHBOURS for y in NEIGHBOURS[x])
    while queue:
        x, y = queue.popleft()
        checks += 1
        if revise(domains, x, y):
            if not domains[x]:
                return False, checks
            queue.extend((z, x) for z in NEIGHBOURS[x] if z != y)
    return True, checks


domains = {region: set(COLOURS) for region in NEIGHBOURS}
print("nothing given:", ac3(domains), "domain sizes", {r: len(d) for r, d in domains.items()})
domains = {region: set(COLOURS) for region in NEIGHBOURS}
domains["A"], domains["B"] = {"red"}, {"green"}
consistent, checks = ac3(domains)
print("A red, B green:", consistent, "after", checks, "checks")
for region in sorted(domains):
    print(" ", region, sorted(domains[region]))
