def accumulated_grads(grad_of_sum, micro_batches):
    """Gradient of the mean loss over all examples of all micro-batches.
    grad_of_sum(batch) returns the gradient of the SUM of the batch's losses
    (a list of arrays). Each is divided by the total count, not by its own."""
    total = sum(len(b[1]) for b in micro_batches)
    acc = None
    for batch in micro_batches:
        g = grad_of_sum(batch)
        acc = g if acc is None else [a + b for a, b in zip(acc, g, strict=True)]
    return [a / total for a in acc]
