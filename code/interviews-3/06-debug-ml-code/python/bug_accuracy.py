

def accuracy(logits, labels):
    """Share of rows whose arg-max equals the label; labels come as (B, 1)."""
    pred = logits.argmax(dim=1)  # (B,)
    return (pred == labels).float().mean().item()
