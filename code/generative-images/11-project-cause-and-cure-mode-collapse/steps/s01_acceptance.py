from lab.toy2d import mixture, modes_covered

GRID, SEEDS = mixture("grid25"), (0, 1, 2, 3, 4)  # 25 modes 1 apart, standard deviation 0.05


def audit(x, radius=3.0):
    """(modes recovered, high-quality share) of samples x, by lab.toy2d.modes_covered."""
    r = modes_covered(x, GRID, radius=radius)
    return r["modes"], r["quality"]


def passes(runs, modes=23, quality=0.9):
    """runs: one (modes, quality) per seed. Every seed must clear both thresholds."""
    return len(runs) == len(SEEDS) and all(m >= modes and q >= quality for m, q in runs)


if __name__ == "__main__":
    good, one_short = [(25, 0.95)] * 5, [(25, 0.95)] * 4 + [(22, 0.95)]
    print("five good seeds:", passes(good))
    print("one seed at 22 modes:", passes(one_short))
    print("four good seeds only:", passes(good[:4]))
    print("blurred, 25 modes at quality 0.85:", passes([(25, 0.85)] * 5))
