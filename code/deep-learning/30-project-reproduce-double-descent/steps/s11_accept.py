from s02_threshold import peaks
from s04_squared import mean_sd, sweep

CE_WIDTHS = (2, 4, 6, 8, 10, 15, 20, 30, 50, 100, 200, 400)


def exact_passes():
    """The largest test loss at k = n for two n, and somewhere else with a ridge of 0.1."""
    return all(peaks(n)[2] == n and peaks(n, 0.1)[2] != n for n in (250, 500))


def peak(table):
    """The width whose mean test error clears the lowest mean before it, and the lowest
    after it, by more than the larger standard deviation; the largest such rise, or None."""
    stats = {w: mean_sd(rows, "test_error") for w, rows in table.items()}
    widths, found = list(stats), []
    for i, w in enumerate(widths[1:-1], start=1):
        before = min(widths[:i], key=lambda v: stats[v][0])
        after = min(stats[v][0] for v in widths[i + 1:])
        margin = max(stats[w][1], stats[before][1])
        rise = stats[w][0] - stats[before][0]
        if rise > margin and stats[w][0] - after > margin:
            found.append((rise, w, before, margin))
    return max(found, default=None)


if __name__ == "__main__":
    passed = exact_passes()
    print(f"exact case, loss peak at k = n for n = 250 and 500, moved by a ridge: {passed}")
    ce = sweep(range(3), widths=CE_WIDTHS, kind="ce")
    runs = {"cross-entropy, noise 0.15, 3 seeds": ce,
            "squared error, noise 0.15, 5 seeds": sweep(),
            "squared error, noise 0, 3 seeds": sweep(range(3), noise=0.0),
            "squared error, noise 0.3, 3 seeds": sweep(range(3), noise=0.3),
            "squared error, decay 0.1, 3 seeds": sweep(range(3), decay=0.1),
            "squared error, decay 1.0, 3 seeds": sweep(range(3), decay=1.0)}
    for name, table in runs.items():
        found = peak(table)
        if found is None:
            print(f"{name:35}  no peak resolved")
        else:
            rise, w, before, margin = found
            print(f"{name:35}  peak at width {w}, {rise:.3f} above width {before}"
                  f" (margin {margin:.3f})")
