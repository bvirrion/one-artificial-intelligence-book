from s01_design import HEADER, SEEDS, curve, encode, labels, show
from s03_scratch import SCRATCH, trained
from s04_contrastive import contrastive
from s04_train import trained as pretrained
from s07_supervised import supervised

TUNE = {**SCRATCH, "trainer": "s07_fine_tune:fine_tune"}  # the same recipe, a trained start


def fine_tune(config):
    """Chapter 24's contrastive encoder for this seed, trained further on the n labels."""
    f = pretrained(seed=config["seed"])[0].train()
    x, y = labels(config["n"], config["seed"])
    return f, supervised(f, None, x, y, config["steps"], lr=config["lr"], seed=config["seed"])


def tuned(n, seed):
    """Features from the encoder fine-tuned on the n labels of this seed."""
    return encode(trained(**TUNE, n=n, seed=seed)[0])


if __name__ == "__main__":
    print(HEADER)
    show("contrastive, frozen", curve(contrastive))
    show("contrastive, fine-tuned", curve(tuned))
    seconds = [trained(**TUNE, n=1_000, seed=s)[1]["seconds"] for s in SEEDS]
    print("fine-tuning seconds at 1,000 labels, per seed: "
          + ", ".join(f"{s:.0f}" for s in seconds))
