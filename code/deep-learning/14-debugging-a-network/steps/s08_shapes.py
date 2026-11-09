import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
target, test_target = train_y.float(), test_y.float()


def train(squeeze, epochs=60):
    """Each digit's value from its pixels -> test squared error, spread of the predictions."""
    torch.manual_seed(0)
    model = mlp((64, 64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        for batch in torch.randperm(len(target)).split(64):
            out = model(train_x[batch].flatten(1))
            loss = F.mse_loss(out.squeeze(1) if squeeze else out, target[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        prediction = model(test_x.flatten(1)).squeeze(1)
    return F.mse_loss(prediction, test_target).item(), prediction.std().item()


print(f"variance of the test targets {test_target.var():.3f}")
for name, squeeze in (("output (N,)  ", True), ("output (N, 1)", False)):
    error, spread = train(squeeze)
    print(f"{name}  test squared error {error:.3f}   spread of the predictions {spread:.3f}")
