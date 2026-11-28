import torch


def batch_invariant(predict, model, x, atol=1e-6):
    """Metamorphic relation: a row's prediction must not depend on the rows
    beside it. Predict the rows in pairs, then all together, and compare."""
    alone = [predict(model, x[i:i + 2])[:1] for i in range(0, len(x), 2)]
    together = predict(model, x)[0::2]
    return torch.allclose(torch.cat(alone), together, atol=atol)
