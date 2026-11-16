from lab.scenes import make_scenes
from s01_layout import MAP_CHANNELS  # noqa: F401  (puts chapter 21 on the path)
from s04_train import trained  # chapter 21
from s08_drift import fine_tune, report, sample


def prior_set(n=40):
    """The frozen model's own samples of one-object captions in the old colours."""
    captions = [c for c in make_scenes(4 * n, seed=24, objects=(1,)).captions
                if "cyan" not in c][:n]
    return sample(trained(), captions) * 2 - 1, captions


if __name__ == "__main__":
    own = prior_set()
    for prior in (0.5, 1.0):
        report(f"LoRA, prior {prior}", fine_tune(prior=prior, prior_set=own))
