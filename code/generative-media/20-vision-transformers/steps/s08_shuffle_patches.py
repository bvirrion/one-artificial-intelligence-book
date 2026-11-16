"""Shuffle the patches of every test image, the same permutation for all: what each ViT reads
from the patches themselves, and what it reads from where they are."""
import runs
import torch
from lab.denoisers import patchify, unpatchify

if __name__ == "__main__":
    images, labels = runs.TEST
    perm = torch.randperm(64, generator=torch.Generator().manual_seed(8))
    shuffled = unpatchify(patchify(images, 4)[:, perm], 4, 3, (32, 32))
    print("ViT            test     " + "  ".join(f"{k:>8}" for k in runs.KINDS))
    for label, pos in (("positions", True), ("no positions", False)):
        model = runs.load("vit", 20_000, positions=pos)[0]
        for test, x in (("as drawn", images), ("shuffled", shuffled)):
            acc = runs.accuracy(model, x, labels)
            cells = "  ".join(f"{acc[k]:7.1f}%" for k in runs.KINDS)
            print(f"{label:<13}  {test:<8} {cells}")
