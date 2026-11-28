from collections import Counter


def count_by_component(model):
    """Trainable values per top-level child of the model, each tensor once even
    when two modules share it, and the total."""
    counts, seen = Counter(), set()
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) in seen or not p.requires_grad:
            continue  # a tied weight is counted under its first name; frozen: none
        seen.add(id(p))
        counts[name.split(".")[0]] += p.numel()
    return dict(counts), sum(counts.values())
