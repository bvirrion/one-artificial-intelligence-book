import torch
from lab.toy2d import mixture
from s01_energy import energy_net, grid, log_partition


def flat_grad(scalar, params):
    return torch.cat([g.flatten() for g in torch.autograd.grad(scalar, params)])


if __name__ == "__main__":
    energy, net = energy_net()
    params = list(net.parameters())
    x = mixture("ring8").sample(512, torch.Generator().manual_seed(0))
    log_lik = -energy(x).mean() - log_partition(energy, 6.0, 241)  # exact, up to the grid
    whole = flat_grad(log_lik, params)
    pts, _ = grid(6.0, 241)
    weights = torch.softmax(-energy(pts), 0).detach()  # the model's density on the grid
    data_term = -flat_grad(energy(x).mean(), params)
    model_term = flat_grad((weights * energy(pts)).sum(), params)
    print(f"|data term| {data_term.norm():.4f}, |model term| {model_term.norm():.4f}")
    print(f"largest gap between autograd and data term + model term:"
          f" {(whole - (data_term + model_term)).abs().max():.2e}")
