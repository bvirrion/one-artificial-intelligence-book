import torch
from s04_coupling import AffineCoupling


def check_layer(layer, x):
    """Before training: does the inverse undo the layer, and is the log-determinant right?"""
    y, logdet = layer(x)
    rebuilt = layer.inverse(y)
    jac = torch.func.vmap(torch.func.jacrev(lambda v: layer(v[None])[0][0]))(x)
    exact = torch.linalg.slogdet(jac).logabsdet
    return (rebuilt - x).abs().max().item(), (logdet - exact).abs().max().item()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 6, dtype=torch.float64)
    for mask in ([1, 1, 1, 0, 0, 0], [1, 0, 1, 0, 1, 0]):
        layer = AffineCoupling(torch.tensor(mask)).double()
        inverse_error, logdet_error = check_layer(layer, x)
        print(f"mask {mask}: largest |inverse(forward(x)) - x| {inverse_error:.1e},"
              f" largest log-determinant error {logdet_error:.1e}")
