"""Exercise 8: a GRU step as PyTorch writes it and as Cho et al. wrote it, against nn.GRU."""
import torch
from torch import nn

torch.manual_seed(0)
gru = nn.GRU(4, 6, batch_first=True)
W_r, W_z, W_n = gru.weight_ih_l0.chunk(3)
U_r, U_z, U_n = gru.weight_hh_l0.chunk(3)
b_r, b_z, b_in = gru.bias_ih_l0.chunk(3)
c_r, c_z, b_hn = gru.bias_hh_l0.chunk(3)
x = torch.randn(2, 8, 4)


def step(x_t, h, reset_after):
    r = torch.sigmoid(x_t @ W_r.T + b_r + h @ U_r.T + c_r)
    z = torch.sigmoid(x_t @ W_z.T + b_z + h @ U_z.T + c_z)
    if reset_after:  # PyTorch: the reset gate scales U h after the product
        n = torch.tanh(x_t @ W_n.T + b_in + r * (h @ U_n.T + b_hn))
    else:  # Cho et al. 2014, equation (8): the reset gate scales h before it
        n = torch.tanh(x_t @ W_n.T + b_in + (r * h) @ U_n.T + b_hn)
    return (1 - z) * n + z * h


with torch.no_grad():
    out, _ = gru(x)
    for reset_after in (True, False):
        h, states = torch.zeros(2, 6), []
        for t in range(8):
            h = step(x[:, t], h, reset_after)
            states.append(h)
        gap = (torch.stack(states, 1) - out).abs().max().item()
        print(f"reset {'after' if reset_after else 'before'} the product: largest gap to nn.GRU {gap:.1e}")
