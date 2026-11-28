import torch


def predict(model, x):
    """Class probabilities from a trained network with batch normalisation."""
    with torch.no_grad():
        return torch.softmax(model(x), dim=-1)
