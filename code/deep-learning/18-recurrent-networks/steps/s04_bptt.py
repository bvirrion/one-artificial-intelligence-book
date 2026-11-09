import torch
from torch import nn

torch.manual_seed(0)
batch, steps, inputs, hidden = 2, 30, 4, 6
rnn = nn.RNN(inputs, hidden, batch_first=True)
W_xh, W_hh = rnn.weight_ih_l0, rnn.weight_hh_l0
b = rnn.bias_ih_l0 + rnn.bias_hh_l0
x = torch.randn(batch, steps, inputs)


def cell(x_t, h):
    """One step: the new hidden state from this input and the last state."""
    return torch.tanh(x_t @ W_xh.T + h @ W_hh.T + b)


h = torch.zeros(batch, hidden)
norms = {}
for t in range(steps):
    h = cell(x[:, t], h)
    h.register_hook(lambda g, t=t: norms.update({t: g.double().norm().item()}))
loss = h.sum()  # a loss on the last state only
loss.backward()
for lag in (0, 1, 2, 5, 10, 20, 29):
    t = steps - 1 - lag
    print(f"lag {lag:2d}: |dloss/dh| at step {t:2d} = {norms[t]:.1e}")

