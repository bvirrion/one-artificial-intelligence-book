import torch
from lab.images import load_fashion
from lab.nets import small_cnn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
g = torch.Generator().manual_seed(0)


def tint(images):
    """Generated colour: each grey image times a random colour -> (N, 3, 28, 28)."""
    return images * (0.3 + 0.7 * torch.rand(len(images), 3, 1, 1, generator=g))


x, y, test = tint(train_x[:10_000]), train_y[:10_000], tint(test_x)
stored = x.permute(0, 2, 3, 1).contiguous()  # as image libraries keep them: (N, H, W, C)
stored_test = test.permute(0, 2, 3, 1).contiguous()


def score(to_nchw, epochs=5):
    """Train small_cnn on the images as to_nchw hands them over -> test accuracy."""
    torch.manual_seed(0)
    model, images, test = small_cnn(3, 10), to_nchw(stored), to_nchw(stored_test)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(64):
            loss = F.cross_entropy(model(images[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    right = 0
    with torch.no_grad():
        for part, labels in zip(test.split(1000), test_y.split(1000), strict=True):
            right += (model(part).argmax(1) == labels).sum().item()
    return right / len(test_y)


for name, to_nchw in (("reshape", lambda t: t.reshape(-1, 3, 28, 28)),
                      ("permute", lambda t: t.permute(0, 3, 1, 2))):
    same = torch.equal(to_nchw(stored), x)
    print(f"{name}: equal to the original: {same}   test accuracy {score(to_nchw):.3f}")
