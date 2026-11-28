

def mse(model, x, y):
    """Mean squared error of a regression model; x (B, F), y (B,)."""
    pred = model(x).squeeze(-1)  # (B, 1) -> (B,), never (B, B) by broadcasting
    assert pred.shape == y.shape, (pred.shape, y.shape)
    return ((pred - y) ** 2).mean()
