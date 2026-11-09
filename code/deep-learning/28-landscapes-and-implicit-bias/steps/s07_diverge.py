import torch
from s01_path import f, flat, mlp, x

TOP = 2.70  # the network's top eigenvalue at its start, printed by s06

if __name__ == "__main__":
    for lr in (0.7, 0.8):
        w = 1.0
        for _ in range(50):
            w = w - lr * TOP * w  # gradient descent on TOP * w^2 / 2
        print(f"quadratic, lr {lr} (lr * top {lr * TOP:.2f}): |w| after 50 steps "
              f"{abs(w):.3g}")
    for lr in (0.8, 1.5, 2.0, 3.0):
        model = mlp()
        theta = flat(model)
        for _ in range(200):
            theta = theta - lr * torch.func.grad(f, argnums=1)(model, theta)
        torch.nn.utils.vector_to_parameters(theta, model.parameters())
        with torch.no_grad():
            first = torch.relu(model[0](x))
            second = torch.relu(model[2](first))
        silent = int((first.amax(0) == 0).sum() + (second.amax(0) == 0).sum())
        print(f"network, lr {lr} (lr * top {lr * TOP:.2f}): loss after 200 steps "
              f"{f(model, theta):.4g}, hidden units that never fire {silent} of 64")
