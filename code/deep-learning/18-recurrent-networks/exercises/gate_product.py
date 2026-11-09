"""Exercise 7: the gradient that reaches the first symbol of a lag-100 sequence, at the start, against sigma(b)^lag."""
import math

import torch
from rnn_steps import load
from torch import nn
from torch.nn import functional as F

names = load("s11_forget_bias", "\nfor value in")
gate_bias, delay_batch = names["gate_bias"], names["delay_batch"]
x, y = delay_batch(100, 64, torch.Generator().manual_seed(0))
for value in (0.0, 1.0, 2.0, 4.0):
    torch.manual_seed(0)
    model = gate_bias(value, nn.LSTM)
    vectors = model.embed(x).detach().requires_grad_()
    out, _ = model.rnn(vectors)
    F.cross_entropy(model.head(out[:, -1]), y).backward()
    grad = vectors.grad.double()  # float32 squares of 1e-30 would underflow to 0
    first, last = grad[:, 0].norm().item(), grad[:, -1].norm().item()
    sigma = 1 / (1 + math.exp(-value))
    print(f"forget bias {value}: |grad| at the first symbol / at GO = {first / last:.1e};"
          f" sigma(b) = {sigma:.3f}, sigma(b)^100 = {sigma ** 100:.1e}")
