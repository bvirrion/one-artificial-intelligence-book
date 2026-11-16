import torch
from lab.genmetrics import nearest_distance
from lab.images import load_digits
from s03_kernels import kde_log_density
from s05_sample_kde import sample_kde
from s06_copies import copy_rate

if __name__ == "__main__":
    # 1,400 training and 397 test images, 8 x 8 in [0, 1]
    train_x, _, test_x, _ = load_digits()
    train, test = train_x.flatten(1), test_x.flatten(1)  # 64 numbers per image
    print("bandwidth   train ll   test ll")
    best = None
    for h in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        tr = kde_log_density(train, train, h).mean().item()
        te = kde_log_density(test, train, h).mean().item()
        print(f"{h:9.2f}  {tr:9.1f}  {te:8.1f}")
        if best is None or te > best[1]:
            best = (h, te)
    h = best[0]
    s = sample_kde(train, h, 397, torch.Generator().manual_seed(2))
    source = torch.randint(
        0, len(train), (397,), generator=torch.Generator().manual_seed(2)
    )
    rate, threshold = copy_rate(s, train, test)
    print(f"best bandwidth {h}: copy rate {rate:.3f} (threshold {threshold:.3f})")
    dist, nearest = nearest_distance(s, train)
    print(f"samples: median distance to the nearest training image {dist.median():.3f}")
    print(f"test images: median distance {nearest_distance(test, train)[0].median():.3f}")
    print(
        f"samples whose nearest training image is the one they were made from: "
        f"{(nearest == source).double().mean():.3f}"
    )
