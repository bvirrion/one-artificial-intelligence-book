import torch


def predict(model, x):
    """Class probabilities from a trained network with batch normalisation."""
    model.eval()  # running statistics, not the batch's: a row's answer is its own
    with torch.no_grad():
        return torch.softmax(model(x), dim=-1)
