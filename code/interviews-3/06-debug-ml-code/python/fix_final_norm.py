import torch


def logits(model, ids):
    """The lab GPT's forward pass written out, for a probe; ids (B, T)."""
    x = model.token(ids) + model.position(torch.arange(ids.shape[1]))
    for block in model.blocks:
        x = block(x)
    return model.head(model.norm(x))  # the final norm the head was trained behind
