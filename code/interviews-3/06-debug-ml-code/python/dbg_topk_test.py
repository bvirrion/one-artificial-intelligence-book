import torch


def reference_top_k(logits, labels, k):
    """Top-k accuracy from its definition: rank each row's classes by hand."""
    hits = 0
    for row, label in zip(logits.tolist(), labels.tolist(), strict=True):
        ranked = sorted(range(len(row)), key=lambda c: -row[c])
        hits += label in ranked[:k]
    return hits / len(labels)


def hand_case(top_k_accuracy):
    """Worked on paper: row 0 ranks classes 1, 2, 0, so its label 2 is second;
    row 1 ranks 0, 2, 1, so its label 1 is last. Expect 0, 1/2 and 1."""
    logits = torch.tensor([[0.1, 0.9, 0.5], [0.8, 0.1, 0.3]])
    labels = torch.tensor([2, 1])
    return [top_k_accuracy(logits, labels, k) for k in (1, 2, 3)] == [0.0, 0.5, 1.0]


def agrees(top_k_accuracy, logits, labels, k):
    want = reference_top_k(logits, labels, k)
    return abs(top_k_accuracy(logits, labels, k) - want) < 1e-6  # a float32 mean
