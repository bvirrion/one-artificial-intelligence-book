from pathlib import Path

from s05_train import fashion, trained
from s06_collapse import usage

STEPS = Path(__file__).resolve().parent
VARIANTS = {"plain": ("s05_train.py", "plain"), "k-means init": ("s07_kmeans_init.py", "kmeans"),
            "EMA codebook": ("s08_ema.py", "ema"), "dead-code reset": ("s09_reset.py", "reset")}


def variants():
    """The four trained models, each with its training log."""
    return {name: trained(STEPS / file, tag) for name, (file, tag) in VARIANTS.items()}


if __name__ == "__main__":
    x = fashion()[1]
    print("variant           test error  codes used  perplexity  training seconds")
    for name, (model, log) in variants().items():
        error, used, perplexity = usage(model, x)
        print(f"{name:16s}  {error:10.4f}  {used:10d}  {perplexity:10.1f}  {log['seconds']:16.0f}")
