def epoch(model, opt, loss_fn, batches):
    """One epoch; returns the mean training loss."""
    total = 0.0
    for x, y in batches:
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item()  # a float: no graph kept alive
    return total / len(batches)
