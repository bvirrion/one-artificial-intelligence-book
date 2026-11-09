"""Weekend problem: read a map from two points, and measure how noise grows as they line up."""
import numpy as np

TRUE = np.array([[0.8, -0.6], [0.6, 0.8]])
F = np.array([[0, 0], [1, 0], [1, 2], [2, 2], [2, 3], [1, 3], [1, 4], [3, 4], [3, 5], [0, 5]], dtype=float)


def from_two_points(p, q, p_after, q_after):
    P = np.column_stack([p, q])
    A = np.column_stack([p_after, q_after])
    return A @ np.linalg.inv(P)


def measured(phi_deg, sigma=0.01, trials=4000, seed=0):
    rng = np.random.default_rng(seed)
    phi = np.radians(phi_deg)
    p = np.array([1.0, 0.0])
    q = np.array([np.cos(phi), np.sin(phi)])
    errs = np.zeros(trials)
    for i in range(trials):
        pa = TRUE @ p + sigma * rng.normal(size=2)
        qa = TRUE @ q + sigma * rng.normal(size=2)
        errs[i] = np.sum((from_two_points(p, q, pa, qa) - TRUE) ** 2)
    return np.sqrt(errs.mean())


if __name__ == "__main__":
    print("exact recovery:", np.abs(from_two_points(F[1], F[9], TRUE @ F[1], TRUE @ F[9]) - TRUE).max())
    print(f"{'angle':>6}{'measured':>12}{'2 s/sin':>12}{'ratio':>8}")
    for deg in (90, 60, 30, 10, 3, 1, 0.1):
        m = measured(deg)
        predicted = 2 * 0.01 / np.sin(np.radians(deg))
        print(f"{deg:>6}{m:>12.4f}{predicted:>12.4f}{m / predicted:>8.3f}")
    print("pairs of F's corners:")
    best, worst = None, None
    for i in range(1, 10):
        for j in range(i + 1, 10):
            P = np.column_stack([F[i], F[j]])
            if abs(np.linalg.det(P)) < 1e-9:
                continue
            size = np.linalg.norm(np.linalg.inv(P))
            if best is None or size < best[0]:
                best = (size, F[i], F[j])
            if worst is None or size > worst[0]:
                worst = (size, F[i], F[j])
    print("best pair", best[1], best[2], "size of inverse", round(best[0], 4))
    print("worst pair", worst[1], worst[2], "size of inverse", round(worst[0], 4))
