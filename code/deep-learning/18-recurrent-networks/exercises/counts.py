"""Exercise 1: parameters of RNN, GRU and LSTM layers, by formula and from PyTorch."""
from torch import nn

for inputs, hidden in ((16, 64), (32, 128), (512, 1024)):
    one = hidden * (inputs + hidden) + 2 * hidden  # weights from input and state, two bias vectors
    for cell, gates in ((nn.RNN, 1), (nn.GRU, 3), (nn.LSTM, 4)):
        counted = sum(p.numel() for p in cell(inputs, hidden).parameters())
        print(f"inputs {inputs:3d}, hidden {hidden:4d}, {cell.__name__:4s}: formula {gates * one:8d},"
              f" PyTorch {counted:8d}")
