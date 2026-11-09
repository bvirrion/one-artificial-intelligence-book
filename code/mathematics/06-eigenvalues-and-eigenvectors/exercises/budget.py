"""Weekend problem: iterations to six digits, predicted and measured."""
import numpy as np


def steps_to(A, start, tol=1e-6, limit=100_000):
    values, vectors = np.linalg.eigh(A)
    top = vectors[:, -1]
    v = start / np.linalg.norm(start)
    for k in range(1, limit + 1):
        v = A @ v
        v = v / np.linalg.norm(v)
        if np.sqrt(max(0.0, 1 - (v @ top) ** 2)) < tol:
            return k
    return None


def predicted(A):
    values = np.sort(np.abs(np.linalg.eigvalsh(A)))[::-1]
    return np.log(1e6) / np.log(values[0] / values[1])


def rayleigh_steps(A, start, tol=1e-6):
    values = np.linalg.eigvalsh(A)
    v = start / np.linalg.norm(start)
    for k in range(1, 100_000):
        v = A @ v
        v = v / np.linalg.norm(v)
        if abs(v @ A @ v - values[-1]) / abs(values[-1]) < tol:
            return k
    return None


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    B = np.array([[4.0, 1.0], [1.0, 3.5]])
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    C = Q @ np.diag([10.0, 9.9, 5.0, 2.0, 1.0]) @ Q.T
    for name, M in (("A", A), ("B", B), ("C", C)):
        taken = [steps_to(M, rng.normal(size=len(M))) for _ in range(200)]
        ray = [rayleigh_steps(M, rng.normal(size=len(M))) for _ in range(50)]
        print(f"{name}: predicted {predicted(M):.1f}; measured median {np.median(taken):.0f}, "
              f"min {min(taken)}, max {max(taken)}; Rayleigh median {np.median(ray):.0f}")
    D = np.diag([5.0, 4.0, 1.0])
    good = np.array([1.0, 1.0, 1.0])
    lacking = np.array([1.0, 0.0, 1.0])
    print("D predicted:", round(predicted(D), 1))
    print("D with a full start:", steps_to(D, good))
    print("D with no second component:", steps_to(D, lacking), " at rate 5/1:", round(np.log(1e6) / np.log(5.0), 1))
    far = np.array([1e-6, 1.0, 1.0])
    print("start with a tiny top component:", steps_to(D, far))
