import torch


def train(model, batches, epochs, lr, gamma):
    """SGD with the learning rate multiplied by gamma after every epoch.
    Returns the learning rate used in each epoch."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    used = []
    for _ in range(epochs):
        used.append(opt.param_groups[0]["lr"])
        for x, y in batches:
            opt.zero_grad()
            ((model(x).squeeze(-1) - y) ** 2).mean().backward()
            opt.step()
        sched.step()  # once per epoch, as the schedule is defined
    return used
