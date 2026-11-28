from torch import nn


def decay_groups(model, weight_decay):
    """AdamW parameter groups: decay the weight matrices of linear layers, and
    nothing else (no biases, norm gains or embeddings). Each tensor is placed
    once, by the first module that holds it, so a tied head stays an embedding."""
    decay, rest, seen = [], [], set()
    for module in model.modules():  # registration order: the token embedding first
        for name, p in module.named_parameters(recurse=False):
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            if isinstance(module, nn.Linear) and name == "weight":
                decay.append(p)
            else:
                rest.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": rest, "weight_decay": 0.0}]
