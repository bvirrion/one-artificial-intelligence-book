from s04_train import trained
from s05_probe import probe
from torch import nn


def no_head(seed=0):
    """No projection head: the loss reads the encoder's 128 numbers directly."""
    return nn.Identity()


if __name__ == "__main__":
    f, h, _ = trained()
    print(f"trained with a head, probe on the encoder's output: {probe(f):.3f}")
    both = nn.Sequential(f, h)
    print(f"trained with a head, probe on the head's output:    {probe(both):.3f}")
    bare, _, _ = trained(head="s09_head:no_head")
    print(f"trained without a head, probe on the encoder:       {probe(bare):.3f}")
