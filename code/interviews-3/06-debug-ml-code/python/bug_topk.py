

def top_k_accuracy(logits, labels, k):
    """Share of rows whose label is among the k highest-scoring classes."""
    top = logits.argsort(dim=1)[:, :k]
    return (top == labels[:, None]).any(dim=1).float().mean().item()
