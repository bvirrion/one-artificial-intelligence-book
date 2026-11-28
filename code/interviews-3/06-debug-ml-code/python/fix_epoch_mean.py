import torch


@torch.no_grad()
def dataset_loss(model, loss_fn, batches):
    """The mean loss per example over a dataset, batch by batch."""
    total = sum(loss_fn(model(x), y).item() * len(x) for x, y in batches)
    return total / sum(len(x) for x, _ in batches)  # the last batch may be smaller
