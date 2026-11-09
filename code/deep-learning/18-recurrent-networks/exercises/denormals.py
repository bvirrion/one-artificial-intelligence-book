"""Exercise 4: milliseconds per training step of the lag-100 and lag-200 LSTM, with and without denormals."""
import time

import torch
from rnn_steps import load
from torch import nn
from torch.nn import functional as F

names = load("s11_forget_bias", "\nfor value in")
gate_bias, delay_batch = names["gate_bias"], names["delay_batch"]
for flush in (False, True):
    torch.set_flush_denormal(flush)
    for lag in (100, 200):
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        model = gate_bias(0.0, nn.LSTM)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        start = time.perf_counter()
        for _ in range(30):
            x, y = delay_batch(lag, 64, g)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ms = (time.perf_counter() - start) / 30 * 1000
        print(f"flush denormals {str(flush):5s}, lag {lag}: {ms:4.0f} ms per step on this laptop")
