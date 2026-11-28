

def mse(model, x, y):
    """Mean squared error of a regression model; x (B, F), y (B,)."""
    pred = model(x)  # (B, 1)
    return ((pred - y) ** 2).mean()
