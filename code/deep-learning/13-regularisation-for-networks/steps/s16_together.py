import copy
import statistics

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000], train_y[:1000]
val_x, val_y = train_x[50000:51000], train_y[50000:51000]


def net(extra=nn.Identity):
    """784-256-256-10, with an extra() layer after each hidden ReLU: nothing yet."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(), extra(),
        nn.Linear(256, 256), nn.ReLU(), extra(),
        nn.Linear(256, 10),
    )


def evaluate(model, images, labels):
    """Accuracy and mean cross-entropy, in evaluation mode."""
    model.eval()
    with torch.no_grad():
        out = model(images)
    model.train()
    return (out.argmax(1) == labels).float().mean().item(), F.cross_entropy(out, labels).item()


def train(extra=nn.Identity, epochs=50, seed=0, watch=False, patience=None, restore=True, smoothing=0.0):
    """Adam at 0.001 in batches of 64 -> model, [(train acc, loss, test acc, loss)].

    With a patience, stop once the validation loss has not improved for that many
    epochs, put the best weights back if restore is set, and add the last epoch and
    the best one to the final scores."""
    torch.manual_seed(seed)
    model = net(extra)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history, best = [], (float("inf"), 0, None)
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(1000).split(64):
            images, labels = x[batch], y[batch]
            loss = F.cross_entropy(model(images), labels, label_smoothing=smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if watch or (epoch == epochs and not patience):
            history.append(evaluate(model, x, y) + evaluate(model, test_x, test_y))
        if patience:
            val_loss = evaluate(model, val_x, val_y)[1]
            if val_loss < best[0]:
                best = (val_loss, epoch, copy.deepcopy(model.state_dict()))
            elif epoch - best[1] >= patience:
                break
    if patience:
        if restore:
            model.load_state_dict(best[2])
        history.append(evaluate(model, x, y) + evaluate(model, test_x, test_y) + (epoch, best[1]))
    return model, history


def report(name, runs):
    """Means over seeds of the last epoch's scores, with the spread of the test scores."""
    train_acc, acc, loss = ([h[-1][i] for _, h in runs] for i in (0, 2, 3))
    print(f"{name:16s} train acc {statistics.mean(train_acc):.3f}"
          f"  test acc {statistics.mean(acc):.3f} +- {statistics.stdev(acc):.3f}"
          f"  test loss {statistics.mean(loss):.3f} +- {statistics.stdev(loss):.3f}")


report("drop+smooth", [train(lambda: nn.Dropout(0.5), seed=s, smoothing=0.1) for s in range(5)])
runs = [train(lambda: nn.Dropout(0.5), epochs=100, seed=s, patience=5, smoothing=0.1) for s in range(5)]
report("drop+smooth+stop", runs)
print(f"{'':16s} stopped after epochs {[h[-1][4] for _, h in runs]}, best at {[h[-1][5] for _, h in runs]}")
