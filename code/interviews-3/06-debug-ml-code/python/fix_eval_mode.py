import torch


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        return ((model(x).squeeze(-1) - y) ** 2).mean().item()


def fit(model, batches, val, epochs, lr):
    """Train for some epochs, evaluating after each one."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        model.train()  # evaluate() left the model in eval mode
        for x, y in batches:
            opt.zero_grad()
            ((model(x).squeeze(-1) - y) ** 2).mean().backward()
            opt.step()
        history.append(evaluate(model, *val))
    return history
