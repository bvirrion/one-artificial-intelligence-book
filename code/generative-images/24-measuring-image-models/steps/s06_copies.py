from lab.genmetrics import nearest_distance
from s01_two_models import HELD, TRAIN, fid, model_a, model_b


def copier(n):
    """A model that has memorised its training set and returns it."""
    return TRAIN[:n]


if __name__ == "__main__":
    train = TRAIN[:20_000]  # the part of the training set the check searches
    held = nearest_distance(HELD[:500].flatten(1), train.flatten(1))[0].median()
    for name, make in (("copier", copier), ("model A", model_a), ("model B", model_b)):
        x = make(5000)
        nearest = nearest_distance(x[:500].flatten(1), train.flatten(1))[0]
        copies = int((nearest < 0.5).sum())
        print(f"{name:8}: FID {fid(x):5.1f}; nearest training image at median"
              f" {float(nearest.median()):5.2f}, copies (under 0.5) {copies:3} of 500")
    print(f"for scale: unseen real images sit at median {float(held):.2f}")
