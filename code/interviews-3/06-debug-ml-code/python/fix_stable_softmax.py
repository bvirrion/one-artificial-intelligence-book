

def stable_softmax(x):
    """Softmax of each row of x (B, C), shifted by the row maximum for stability."""
    z = x - x.max(dim=1, keepdim=True).values  # (B, 1): one maximum per row
    return z.exp() / z.exp().sum(dim=1, keepdim=True)
