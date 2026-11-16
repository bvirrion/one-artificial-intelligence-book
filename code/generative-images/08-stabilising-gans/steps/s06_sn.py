import torch
from s01_lines import mlp
from s03_critic import report, train_critic
from s04_clip_range import separation
from torch.nn.utils.parametrizations import spectral_norm


def normalised(seed=0, width=64):
    """The same critic with every weight matrix divided by its top singular value, estimated
    by one step of power iteration per forward pass in training."""
    f = mlp(width=width, seed=seed)
    for i in (0, 2, 4):
        f[i] = spectral_norm(f[i], n_power_iterations=1)
    return f


if __name__ == "__main__":
    f = train_critic(layers=normalised()).eval()
    with torch.no_grad():
        top = [torch.linalg.matrix_norm(f[i].weight, ord=2).item() for i in (0, 2, 4)]
    print("top singular value of each layer:", " ".join(f"{s:.3f}" for s in top))
    gap, mean, high, _ = report(f)
    print(f"E_p f - E_q f {gap:.3f}; |grad f| on the lines mean {mean:.3f}, max {high:.3f};"
          f" P(f(x) > f(y)) {separation(f):.3f}")
