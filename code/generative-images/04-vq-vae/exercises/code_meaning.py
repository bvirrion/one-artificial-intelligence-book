"""Exercise 7: does a code say which garment it is, or only what the patch looks like?"""
import _path  # noqa: F401
import torch
from lab.images import load_fashion
from s10_compare import variants
from s11_prior import code_grids


def information(codes, labels, classes=10):
    """Mutual information between a code and the class, in bits, from counts."""
    joint = torch.zeros(int(codes.max()) + 1, classes)
    joint.index_put_((codes, labels), torch.ones(len(codes)), accumulate=True)
    joint /= joint.sum()
    pc, pl = joint.sum(1, keepdim=True), joint.sum(0, keepdim=True)
    nz = joint > 0
    return (joint[nz] * (joint[nz] / (pc @ pl)[nz]).log2()).sum().item()


tx, ty, _, _ = load_fashion()
x, y = tx[:20000].view(-1, 1, 28, 28), ty[:20000]
model = variants()["dead-code reset"][0]
grids = code_grids(model, x)
print("class entropy: 3.32 bits at most (10 classes)")
for name, (r, c) in (("corner (0, 0)", (0, 0)), ("edge (0, 3)", (0, 3)), ("centre (3, 3)", (3, 3)),
                     ("lower middle (5, 3)", (5, 3))):
    codes = grids[:, r, c]
    shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(0))]
    print(f"{name:20s} codes seen {len(codes.unique()):4d}  information about the class"
          f" {information(codes, y):.2f} bits (shuffled labels {information(codes, shuffled):.2f})")
