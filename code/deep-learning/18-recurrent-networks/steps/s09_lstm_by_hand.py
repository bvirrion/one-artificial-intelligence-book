import torch
from torch import nn

torch.manual_seed(0)
batch, steps, inputs, hidden = 2, 5, 4, 6
lstm = nn.LSTM(inputs, hidden, batch_first=True)
x = torch.randn(batch, steps, inputs)
W = torch.cat([lstm.weight_ih_l0, lstm.weight_hh_l0], dim=1)  # (4 * hidden, inputs + hidden)
b = lstm.bias_ih_l0 + lstm.bias_hh_l0


def lstm_cell(x_t, h, c):
    """The four equations: input gate, forget gate, candidate, output gate."""
    i, f, g, o = (torch.cat([x_t, h], dim=1) @ W.T + b).chunk(4, dim=1)  # PyTorch's order
    i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
    c = f * c + i * g  # keep part of the old memory, write part of the new
    h = o * torch.tanh(c)  # show part of the memory
    return h, c


h, c = torch.zeros(batch, hidden), torch.zeros(batch, hidden)
outs = []
for t in range(steps):
    h, c = lstm_cell(x[:, t], h, c)
    outs.append(h)
out, (last_h, last_c) = lstm(x)
print(f"by hand against nn.LSTM: outputs {(torch.stack(outs, 1) - out).abs().max():.1e},"
      f" last cell state {(c - last_c[0]).abs().max():.1e}")
print(f"{sum(p.numel() for p in lstm.parameters())} parameters, four times nn.RNN's"
      f" {sum(p.numel() for p in nn.RNN(inputs, hidden).parameters())}")
