import torch


def train(model, x, y, steps, lr):
    """Full-batch gradient descent on the mean squared error."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = ((model(x).squeeze(-1) - y) ** 2).mean()
        loss.backward()
        opt.step()
    return model
