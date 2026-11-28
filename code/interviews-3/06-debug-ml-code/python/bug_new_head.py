import torch


def finetune(model, n_classes, batches, lr):
    """Replace the classifier head for a new task and train the whole model."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.head = torch.nn.Linear(model.head.in_features, n_classes)
    for x, y in batches:
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    return model
