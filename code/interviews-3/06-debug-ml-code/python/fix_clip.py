import torch


def step(model, opt, loss_fn, x, y, max_norm):
    """One step with the gradient norm clipped to max_norm."""
    opt.zero_grad()
    loss_fn(model(x), y).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)  # after backward
    opt.step()
