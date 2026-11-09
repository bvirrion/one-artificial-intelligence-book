import torch
from torch import nn

torch.manual_seed(0)
batch, steps, inputs, hidden = 2, 5, 4, 6
rnn = nn.RNN(inputs, hidden, batch_first=True)
W_xh, W_hh = rnn.weight_ih_l0, rnn.weight_hh_l0
b = rnn.bias_ih_l0 + rnn.bias_hh_l0
x = torch.randn(batch, steps, inputs)


def cell(x_t, h):
    """One step: the new hidden state from this input and the last state."""
    return torch.tanh(x_t @ W_xh.T + h @ W_hh.T + b)


h = torch.zeros(batch, hidden)
states = []
for t in range(steps):
    h = cell(x[:, t], h)
    states.append(h)
by_hand = torch.stack(states, dim=1)

out, last = rnn(x)
print(f"inputs {tuple(x.shape)} -> states {tuple(by_hand.shape)}, last {tuple(last.shape)}")
print(f"by hand against nn.RNN: {(by_hand - out).abs().max():.1e}")
print(f"{sum(p.numel() for p in rnn.parameters())} parameters, the same at all {steps} steps")
