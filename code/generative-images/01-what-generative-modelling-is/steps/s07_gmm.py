import torch
from lab.toy2d import modes_covered
from s01_points import RING, points
from sklearn.mixture import GaussianMixture


def fit_gmm(train, k):
    """A mixture of k Gaussians fitted by expectation-maximisation (Book 2, chapter 21)."""
    return GaussianMixture(n_components=k, random_state=0).fit(train.numpy())


def gmm_samples(gmm, n, seed=2):
    gmm.random_state = seed
    x, _ = gmm.sample(n)
    return torch.from_numpy(x).float()


if __name__ == "__main__":
    train, test = points()
    gmm = fit_gmm(train, 8)
    print(f"8 components: test log-likelihood {gmm.score(test.numpy()):.3f}")
    print("weights", " ".join(f"{w:.3f}" for w in gmm.weights_))
    radii = torch.from_numpy(gmm.means_).norm(dim=1)
    print(
        "distance of each mean from the origin",
        " ".join(f"{r:.2f}" for r in radii.tolist()),
    )
    cover = modes_covered(gmm_samples(gmm, 2000), RING)
    print(
        f"samples: {cover['modes']} of {cover['of']} modes, "
        f"high-quality share {cover['quality']:.3f}"
    )
