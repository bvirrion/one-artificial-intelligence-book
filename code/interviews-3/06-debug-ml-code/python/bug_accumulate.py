def accumulate(model, loss_fn, micro_batches):
    """Gradients of one large batch, from k equal micro-batches that fit in memory."""
    model.zero_grad()
    for x, y in micro_batches:
        loss = loss_fn(model(x), y)  # a mean over the micro-batch
        loss.backward()
