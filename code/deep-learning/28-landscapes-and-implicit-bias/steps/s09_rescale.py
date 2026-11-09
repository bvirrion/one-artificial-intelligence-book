import torch
from s01_path import f, mlp, train, x
from s04_power import hvp_at
from s05_sign import top


def rescale(model, theta, alpha):
    """Dinh et al.'s move: the weights and biases into the first hidden layer times alpha,
    the weights out of it divided by alpha. Since relu(alpha z) = alpha relu(z), alpha > 0,
    the network computes the same function."""
    parts = list(torch.split(theta, [p.numel() for p in model.parameters()]))
    parts[0], parts[1], parts[2] = alpha * parts[0], alpha * parts[1], parts[2] / alpha
    return torch.cat(parts)


def outputs(model, theta):
    torch.nn.utils.vector_to_parameters(theta, model.parameters())
    with torch.no_grad():
        return model(x)


if __name__ == "__main__":
    model = mlp()
    end = train(model)
    print("alpha    largest change of an output   training loss   top eigenvalue")
    for alpha in (1.0, 10.0, 100.0, 1_000.0, 0.1):
        theta = rescale(model, end, alpha)
        change = (outputs(model, theta) - outputs(model, end)).abs().max().item()
        print(f"{alpha:7g}{change:30.1e}{f(model, theta):16.6f}"
              f"{top(hvp_at(model, theta), len(theta)):17.6g}")
