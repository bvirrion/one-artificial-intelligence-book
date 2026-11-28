

def top_k_accuracy(logits, labels, k):
    """Share of rows whose label is among the k highest-scoring classes."""
    top = logits.topk(k, dim=1).indices  # the k largest, not the k smallest
    return (top == labels[:, None]).any(dim=1).float().mean().item()
