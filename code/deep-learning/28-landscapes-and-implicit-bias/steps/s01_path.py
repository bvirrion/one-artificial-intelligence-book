import torch
from lab.images import load_digits
from torch import nn
from torch.func import functional_call

torch.set_default_dtype(torch.float64)
train_x, y, test_x, test_y = load_digits()  # 1,400 and 397 images of 8 x 8 pixels
x, test_x = train_x.flatten(1).double(), test_x.flatten(1).double()


def mlp(seed=0, width=32):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, 10))


def flat(model):
    return nn.utils.parameters_to_vector(model.parameters()).detach()


def f(model, theta, inputs=x, labels=y):
    """The loss at the parameters theta, a flat vector: half the squared distance to the
    one-hot labels, averaged over the images."""
    shapes, i = {}, 0
    for name, p in model.named_parameters():
        shapes[name], i = theta[i:i + p.numel()].view_as(p), i + p.numel()
    out = functional_call(model, shapes, (inputs,))
    return 0.5 * ((out - torch.eye(10)[labels]) ** 2).sum(1).mean()


def accuracy(model, theta, inputs=test_x, labels=test_y):
    nn.utils.vector_to_parameters(theta, model.parameters())
    with torch.no_grad():
        return (model(inputs).argmax(1) == labels).double().mean().item()


def train(model, lr=0.2, steps=5_000, watch=None):
    """Full-batch gradient descent on f; watch(step, theta) is called before every step."""
    theta = flat(model)
    for step in range(steps):
        if watch is not None:
            watch(step, theta)
        theta = theta - lr * torch.func.grad(lambda t: f(model, t))(theta)
    return theta


if __name__ == "__main__":
    model = mlp()
    start = flat(model)
    end = train(model)
    print(f"{len(start):,} parameters; training loss {f(model, start):.4f} -> "
          f"{f(model, end):.4f}, test accuracy {accuracy(model, end):.3f}")
    print("alpha   training loss   test loss")
    for alpha in torch.linspace(-0.5, 1.5, 9).tolist():
        theta = (1 - alpha) * start + alpha * end
        print(f"{alpha:5.2f}{f(model, theta):16.4f}{f(model, theta, test_x, test_y):12.4f}")
