import torch
from torch import nn

torch.manual_seed(0)
batch, steps, inputs, hidden = 2, 100, 4, 32
rnn = nn.RNN(inputs, hidden, batch_first=True)
W_xh, W_hh = rnn.weight_ih_l0, rnn.weight_hh_l0
b = rnn.bias_ih_l0 + rnn.bias_hh_l0
x = torch.randn(batch, steps, inputs)
Q, _ = torch.linalg.qr(torch.randn(hidden, hidden))  # orthogonal: every eigenvalue has size 1


def cell(x_t, h):
    """One step: the new hidden state from this input and the last state."""
    return torch.tanh(x_t @ W_xh.T + h @ W_hh.T + b)


for rho in (0.5, 1.0, 1.5):
    with torch.no_grad():
        W_hh.copy_(rho * Q)
    radius = torch.linalg.eigvals(W_hh).abs().max().item()
    h = torch.zeros(batch, hidden)
    norms = {}
    for t in range(steps):
        h = cell(x[:, t], h)
        h.register_hook(lambda g, t=t, n=norms: n.update({t: g.double().norm().item()}))
    loss = h.sum()  # a loss on the last state only
    loss.backward()
    lags = " ".join(f"{norms[steps - 1 - lag]:8.1e}" for lag in (0, 10, 20, 50, 99))
    print(f"spectral radius {radius:.2f}: |dloss/dh| at lags 0, 10, 20, 50, 99: {lags}")
