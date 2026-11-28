import torch


@torch.no_grad()
def dataset_loss(model, loss_fn, batches):
    """The mean loss per example over a dataset, batch by batch."""
    losses = [loss_fn(model(x), y).item() for x, y in batches]
    return sum(losses) / len(losses)
