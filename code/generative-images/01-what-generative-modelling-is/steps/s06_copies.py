import torch
from lab.genmetrics import nearest_distance
from s01_points import points
from s05_sample_kde import sample_kde


def copy_rate(samples, train, test, share=0.05):
    """The share of samples nearer a training point than the nearest 5 % of test points."""
    threshold = nearest_distance(test, train)[0].quantile(share)
    near = nearest_distance(samples, train)[0] < threshold
    return near.double().mean().item(), threshold.item()


if __name__ == "__main__":
    train, test = points()
    d_test = nearest_distance(test, train)[0]
    rate, threshold = copy_rate(test, train, test)
    print(
        f"test points: median distance to the nearest training point {d_test.median():.4f}"
    )
    print(f"copy threshold (5th percentile of the test distances): {threshold:.4f}")
    for h in (0.003, 0.05, 0.5):
        s = sample_kde(train, h, 2000, torch.Generator().manual_seed(2))
        d = nearest_distance(s, train)[0]
        rate, _ = copy_rate(s, train, test)
        print(f"bandwidth {h:5}: median distance {d.median():.4f}, copy rate {rate:.3f}")
