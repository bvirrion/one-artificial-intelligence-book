

def train_step(model, opt, x, y, wd):
    """One step of mean squared error plus an L2 penalty; returns the batch error."""
    opt.zero_grad()
    pred = model(x).squeeze(-1)  # the loss needs the graph; detach only for metrics
    err = ((pred - y) ** 2).mean()
    penalty = sum((p ** 2).sum() for p in model.parameters())
    (err + wd * penalty).backward()
    opt.step()
    return err.item()
