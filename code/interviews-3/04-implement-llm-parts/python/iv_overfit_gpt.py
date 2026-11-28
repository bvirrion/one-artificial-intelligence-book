import torch
import torch.nn.functional as F


def overfit_gpt(model, x, y, steps=300, lr=3e-3, clip=1.0, target=0.05):
    """Train on one batch with AdamW and global-norm clipping until the mean
    cross-entropy is below target. Returns the losses."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        losses.append(loss.item())
        if loss.item() < target:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    return losses
