from s01_path import accuracy, mlp, train
from s04_power import hvp_at
from s05_sign import top
from s08_batch import BATCHES, SEEDS, run
from s09_rescale import rescale
from scipy.stats import spearmanr


def relative(model, theta):
    """The top eigenvalue of diag|theta| H diag|theta|: the curvature per unit of relative
    change of each weight, so a weight scaled by c scales its share of H by 1/c^2 and of
    the measure by 1."""
    hvp, size = hvp_at(model, theta), theta.abs()
    return top(lambda v: size * hvp(size * v), len(theta))


if __name__ == "__main__":
    model = mlp()
    end = train(model)
    for alpha in (1.0, 1_000.0):
        theta = rescale(model, end, alpha)
        sharp = top(hvp_at(model, theta), len(theta))
        print(f"alpha {alpha:6g}: top eigenvalue {sharp:11.5g}, relative "
              f"{relative(model, theta):.5g}")
    rows = []
    for batch in BATCHES:
        for seed in SEEDS:
            theta = run(batch, seed)[0]
            rows.append((top(hvp_at(model, theta), len(theta)), relative(model, theta),
                         1 - accuracy(model, theta)))
    plain, rel, error = zip(*rows, strict=True)
    print("rank correlation with the test error over the 12 runs of s08:")
    print(f"  top eigenvalue {spearmanr(plain, error)[0]:+.3f}, "
          f"relative {spearmanr(rel, error)[0]:+.3f}, batch size "
          f"{spearmanr([b for b in BATCHES for _ in SEEDS], error)[0]:+.3f}")
    print("relative, run by run:", " ".join(f"{r:.3f}" for r in rel))
