import torch
from lab.maskdiff import maskdiff_loss, maskdiff_sample
from s03_digits import MASK, TEST, digits_model, masked_loss, sample

if __name__ == "__main__":
    model, _ = digits_model()
    with torch.no_grad():
        mine = masked_loss(model, TEST, torch.Generator().manual_seed(7))
        lab = maskdiff_loss(model, TEST, MASK, torch.Generator().manual_seed(7))
    print(f"loss: this chapter's {float(mine):.6f}, lab.maskdiff's {float(lab):.6f}")
    a = sample(model, 8, 16, torch.Generator().manual_seed(8))
    b = maskdiff_sample(model, (8, 64), MASK, 16, torch.Generator().manual_seed(8))
    print("samples identical:", torch.equal(a, b))
